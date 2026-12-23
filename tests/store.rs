use pocket_moe::format::{EMBEDDING_BYTES, EXPERT_BYTES, Header, ModelFile, create};
use pocket_moe::store::{MIN_EXPERTS, Store};
use std::os::unix::fs::FileExt;
use std::path::PathBuf;

const CACHE: usize = MIN_EXPERTS * EXPERT_BYTES;

fn tag(layer: usize, expert: usize) -> [u8; 8] {
    ((layer * 1000 + expert + 1) as u64).to_le_bytes()
}

/// A sparse file. Each expert of layers 0 to 3 has its tag at the start and the end.
fn model(name: &str) -> ModelFile {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let header = Header::new("test".into(), vec![]);
    let file = create(&path, &header).unwrap();
    file.set_len(header.file_len).unwrap();
    for layer in 0..4 {
        for expert in 0..256 {
            let at = header.experts + ((layer * 256 + expert) * EXPERT_BYTES) as u64;
            file.write_all_at(&tag(layer, expert), at).unwrap();
            file.write_all_at(&tag(layer, expert), at + EXPERT_BYTES as u64 - 8).unwrap();
        }
    }
    // Engram row 56 is the first row of the second block. Each group of 32 values has the scale 1,
    // 16 values with code 8 (level 1), and 16 values with code 15 (level 113).
    let mut row = [0xf8u8; 72];
    row.chunks_mut(18).for_each(|b| b[..2].copy_from_slice(&[0x00, 0x3c]));
    file.write_all_at(&row, header.engram + 4096).unwrap();
    // Embedding of token 5: code 3 in position 130, and scale 0.5 for the second block.
    let at = header.embedding + 5 * EMBEDDING_BYTES as u64;
    file.write_all_at(&[3], at + 130).unwrap();
    file.write_all_at(&0.5f32.to_le_bytes(), at + 2048 + 4).unwrap();
    ModelFile::open(&path).unwrap()
}

fn fetch(store: &Store, layer: usize, experts: &[u8]) -> Vec<u8> {
    let mut order = vec![];
    let wanted = store.begin(layer, experts);
    store
        .finish(wanted, &mut |arrived| {
            for (e, bytes) in arrived {
                assert_eq!(bytes.len(), EXPERT_BYTES);
                std::thread::yield_now();
                assert_eq!(bytes[..8], tag(layer, *e as usize), "start of {layer}/{e}");
                assert_eq!(bytes[EXPERT_BYTES - 8..], tag(layer, *e as usize), "end of {layer}/{e}");
                order.push(*e);
            }
        })
        .unwrap();
    order
}

#[test]
fn fetch_returns_exact_bytes() {
    let store = Store::new(&model("exact.pmoe"), CACHE, 4).unwrap();
    let mut order = fetch(&store, 1, &[3, 250, 7, 0]);
    order.sort();
    assert_eq!(order, [0, 3, 7, 250]);
    assert_eq!((store.stats().hits, store.stats().misses), (0, 4));
}

#[test]
fn cached_experts_come_first() {
    let store = Store::new(&model("first.pmoe"), CACHE, 4).unwrap();
    fetch(&store, 0, &[5, 6]);
    let order = fetch(&store, 0, &[90, 5, 91, 6]);
    assert_eq!(order[..2], [5, 6]);
    assert_eq!((store.stats().hits, store.stats().misses), (2, 4));
}

#[test]
fn cache_never_exceeds_its_size() {
    let store = Store::new(&model("size.pmoe"), CACHE, 4).unwrap();
    let all: Vec<u8> = (0..=255).collect();
    for layer in [0, 1, 2, 3, 0] {
        assert_eq!(fetch(&store, layer, &all).len(), 256);
        assert!(store.stats().cached <= MIN_EXPERTS);
    }
    assert!(Store::new(&model("size.pmoe"), CACHE - 1, 4).is_err());
}

#[test]
fn expert_in_use_is_not_replaced() {
    let store = Store::new(&model("pins.pmoe"), CACHE, 4).unwrap();
    let all: Vec<u8> = (0..=255).collect();
    for _ in 0..3 {
        for layer in 0..4 {
            store.prefetch((layer + 1) % 4, 0..256);
            fetch(&store, layer, &all); // `fetch` checks each record while the prefetch fills the cache
        }
    }
}

#[test]
fn least_recent_expert_is_replaced_first() {
    let store = Store::new(&model("recent.pmoe"), CACHE, 4).unwrap();
    let all: Vec<u8> = (0..=255).collect();
    fetch(&store, 0, &all);
    fetch(&store, 1, &all);
    fetch(&store, 0, &[42]);
    fetch(&store, 2, &all[..255]); // replaces all experts of layer 0 but 42
    let before = store.stats();
    fetch(&store, 0, &[42]);
    fetch(&store, 1, &all);
    assert_eq!(store.stats().hits, before.hits + 257);
    fetch(&store, 0, &[41]);
    assert_eq!(store.stats().misses, before.misses + 1);
}

#[test]
fn rows_have_the_correct_values() {
    let store = Store::new(&model("rows.pmoe"), CACHE, 4).unwrap();
    let mut out = vec![9.0; 3 * 128];
    store.engram_rows(&[0, 56, 57], &mut out).unwrap();
    assert!((0..128).all(|i| out[128 + i] == if i % 32 < 16 { 1.0 } else { 113.0 }));
    assert!(out[..128].iter().chain(&out[256..]).all(|v| *v == 0.0));
    let mut out = vec![9.0; 2 * 2048];
    store.embeddings(&[4, 5], &mut out).unwrap();
    assert_eq!(out[2048 + 130], 1.5);
    assert_eq!(out.iter().filter(|v| **v != 0.0).count(), 1);
}

#[test]
fn read_error_is_returned() {
    let file = model("error.pmoe");
    let store = Store::new(&file, CACHE, 4).unwrap();
    fetch(&store, 0, &[1]);
    let short = std::fs::OpenOptions::new().write(true).open(&file.path).unwrap();
    short.set_len(file.header.experts + 10 * EXPERT_BYTES as u64).unwrap();
    for _ in 0..2 {
        assert!(store.finish(store.begin(0, &[1, 20, 21]), &mut |_| ()).is_err());
    }
    assert!(store.engram_rows(&[0], &mut [0.0; 128]).is_err());
    assert_eq!(fetch(&store, 0, &[1, 2]).len(), 2, "the store still works for good records");
}

#[test]
fn a_failed_prefetch_does_not_fail_a_later_request() {
    let file = model("prefetch.pmoe");
    let store = Store::new(&file, CACHE, 4).unwrap();
    let source = std::fs::OpenOptions::new().write(true).open(&file.path).unwrap();
    source.set_len(file.header.experts + 10 * EXPERT_BYTES as u64).unwrap();
    store.prefetch(0, 0..256);
    // This releases the other experts while most of them are not complete.
    store.finish(store.begin(0, &[0]), &mut |_| ()).unwrap();
    while store.stats().bytes_read < 256 * EXPERT_BYTES as u64 {
        std::thread::yield_now();
    }
    source.set_len(file.header.file_len).unwrap();
    let all: Vec<u8> = (0..=255).collect();
    store.finish(store.begin(0, &all), &mut |_| ()).unwrap();
}

#[test]
fn begin_reads_before_finish() {
    let store = Store::new(&model("begin.pmoe"), CACHE, 4).unwrap();
    let wanted = store.begin(2, &[9, 8]);
    while store.stats().cached < 2 {
        std::thread::yield_now();
    }
    let mut count = 0;
    store.finish(wanted, &mut |arrived| count += arrived.len()).unwrap();
    assert_eq!((count, store.stats().misses), (2, 2));
}
