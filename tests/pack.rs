use pocket_moe::format::{BLOCK, EXPERT_BYTES, EXPERTS, GATE_BYTES, Header, LAYERS, ModelFile, Tensor, create};
use pocket_moe::kernels::{Matrix, scalar};
use pocket_moe::pack::Gguf;
use pocket_moe::store::unpack_nibbles;
use std::fs::File;
use std::io::{ErrorKind, Seek, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

fn temp(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    dir.join(name)
}

fn small(name: &str) -> PathBuf {
    let path = temp(name);
    let header = Header::new("test".into(), vec![("a.weight".into(), Tensor::f32(vec![3]))]);
    let file = create(&path, &header).unwrap();
    file.set_len(header.file_len).unwrap();
    path
}

#[test]
fn offsets_are_block_aligned() {
    let file = ModelFile::open(&small("aligned.pmoe")).unwrap();
    for (layer, expert) in [(0, 0), (0, 1), (17, 200), (LAYERS - 1, EXPERTS - 1)] {
        assert_eq!(file.expert_offset(layer, expert) % BLOCK as u64, 0);
    }
    assert_eq!(file.expert_offset(0, 1) - file.expert_offset(0, 0), EXPERT_BYTES as u64);
    assert_eq!(file.expert_offset(1, 0) - file.expert_offset(0, 255), EXPERT_BYTES as u64);
    for row in [0, 55, 56, 160_003_583] {
        let (block, byte) = file.engram_location(row);
        assert_eq!(block % BLOCK as u64, 0);
        assert!(byte + 72 <= BLOCK, "row {row} must not cross a block");
    }
    assert!(file.expert_offset(LAYERS - 1, EXPERTS - 1) + EXPERT_BYTES as u64 <= file.engram_location(0).0);
}

#[test]
fn truncated_file_is_an_error() {
    let path = small("short.pmoe");
    let len = std::fs::metadata(&path).unwrap().len();
    std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(len - 1).unwrap();
    let error = ModelFile::open(&path).err().expect("a short file is not valid");
    assert_eq!(error.kind(), ErrorKind::InvalidData);
    assert!(error.to_string().contains("incomplete"), "{error}");
}

#[test]
fn wrong_magic_is_an_error() {
    let path = small("magic.pmoe");
    let mut file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.rewind().unwrap();
    file.write_all(b"GGUF").unwrap();
    assert_eq!(ModelFile::open(&path).err().unwrap().kind(), ErrorKind::InvalidData);
}

#[test]
fn tensor_outside_the_file_is_an_error() {
    let cases: [(&str, fn(&mut Tensor)); 4] = [
        ("count", |t| t.shape = vec![1 << 62, 1 << 2]),
        ("bytes", |t| t.shape = vec![1 << 62]),
        ("offset", |t| t.offset = u64::MAX - 63),
        ("align", |t| t.offset = 4),
    ];
    for (name, damage) in cases {
        let path = temp(&format!("tensor_{name}.pmoe"));
        let mut header = Header::new("test".into(), vec![("a.weight".into(), Tensor::f32(vec![3]))]);
        damage(header.tensors.get_mut("a.weight").unwrap());
        create(&path, &header).unwrap().set_len(header.file_len).unwrap();
        let error = ModelFile::open(&path).err().unwrap_or_else(|| panic!("{name} is not valid"));
        assert_eq!(error.kind(), ErrorKind::InvalidData, "{name}");
    }
}

#[test]
fn gguf_values_are_correct() {
    let path = temp("small.gguf");
    let mut bytes = b"GGUF\x03\0\0\0".to_vec();
    let text = |s: &str| [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat();
    bytes.extend([2u64, 3].map(u64::to_le_bytes).concat());
    bytes.extend([text("a"), 8u32.to_le_bytes().to_vec(), text("skip")].concat());
    bytes.extend([text("b"), 9u32.to_le_bytes().to_vec(), 8u32.to_le_bytes().to_vec()].concat());
    bytes.extend([2u64.to_le_bytes().to_vec(), text("x"), text("yz")].concat());
    bytes.extend([text("c"), 4u32.to_le_bytes().to_vec(), 7u32.to_le_bytes().to_vec()].concat());
    for (name, kind, offset) in [("q8", 8u32, 0u64), ("q4", 3, 96)] {
        let dims = [32u64, 2].map(u64::to_le_bytes).concat();
        let entry = [text(name), 2u32.to_le_bytes().to_vec(), dims, kind.to_le_bytes().to_vec()].concat();
        bytes.extend([entry, offset.to_le_bytes().to_vec()].concat());
    }
    bytes.resize(bytes.len().next_multiple_of(32) + 96 + 40, 0);
    let start = bytes.len() - 136;
    bytes[start + 34..][..4].copy_from_slice(&[0x00, 0x38, 0xfe, 4]); // the second row: 0.5 * [-2, 4, ...]
    bytes[start + 96..][..5].copy_from_slice(&[0x00, 0x38, 0x00, 0xbc, 0x63]); // 0.5 * code - 1
    std::fs::write(&path, bytes).unwrap();
    let file = Gguf::open(&path).unwrap();
    assert_eq!(file.values("q8", 1, 1).unwrap()[..3], [-1.0, 2.0, 0.0]);
    let q4 = file.values("q4", 0, 1).unwrap();
    assert_eq!((q4[0], q4[1], q4[16]), (0.5, -1.0, 2.0));
    assert!(file.values("other", 0, 1).is_err());
}

/// Set `SOURCE` to the folder of the published files, and `MODEL` to the model file.
#[test]
#[ignore = "needs the published files and the model file"]
fn records_match_the_published_files() {
    let [source, model] = ["SOURCE", "MODEL"].map(|name| std::env::var(name).unwrap());
    let (source, file) = (Path::new(&source), ModelFile::open(model.as_ref()).unwrap());
    let gguf = |name: &str| Gguf::open(&source.join(name)).unwrap();
    let trunk = gguf("trunk-slim.gguf");
    let resident = file.load_resident().unwrap();
    for (name, from) in [
        ("blk.7.hc_ffn_up.weight", &gguf("d4-hc.gguf")),
        ("blk.38.attn_qkv_gate.weight", &gguf("d-qkv-iq4.gguf")),
        ("blk.39.attn_output.weight", &trunk),
        ("output.weight", &trunk),
    ] {
        let Matrix::Q4(w) = resident.matrix(name) else { panic!("{name} has 4 bits") };
        for row in [0, 1, 6, 2047] {
            assert_eq!(scalar::q4_row(&w, row), from.values(name, row, 1).unwrap(), "{name} {row}");
        }
    }
    let router = gguf("router-e256.gguf").values("blk.5.ffn_gate_inp.weight", 0, 256).unwrap();
    assert_eq!(resident.f32("blk.5.ffn_gate_inp.weight"), router);

    let experts = File::open(source.join("qwen4-experts-nvq2-v3hi.nvq")).unwrap();
    for (layer, expert) in [(0, 0), (17, 200), (39, 255)] {
        let record = file.read(file.expert_offset(layer, expert), EXPERT_BYTES).unwrap();
        for (i, size) in [GATE_BYTES, GATE_BYTES, EXPERT_BYTES - 512 - 2 * GATE_BYTES].into_iter().enumerate() {
            let mut at = [0; 8];
            experts.read_exact_at(&mut at, 16 + (layer * 3 + i) as u64 * 24 + 8).unwrap();
            let mut want = vec![0; size];
            experts.read_exact_at(&mut want, u64::from_le_bytes(at) + (expert * size) as u64).unwrap();
            assert!(record[i * GATE_BYTES..][..size] == want, "{layer} {expert} {i}");
        }
    }
    for row in [0, 55, 56, 229_376, 160_003_583] {
        let (block, byte) = file.engram_location(row);
        let bytes = &file.read(block, BLOCK).unwrap()[byte..byte + 72];
        let mut got = [0.0; 128];
        bytes.chunks(18).zip(got.chunks_mut(32)).for_each(|(b, o)| {
            unpack_nibbles(b, &pocket_moe::kernels::CURVED, o);
        });
        assert_eq!(got[..], trunk.values("per_layer_token_embd.weight", row as usize, 1).unwrap(), "row {row}");
    }
}
