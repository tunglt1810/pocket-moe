//! Layout of the model file.

use crate::kernels::{BOOKS, CURVED, LINEAR, Matrix, Q4, Q4_BLOCK, Q4_COLS, Q8, Q8_BLOCK, book_row_bytes};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Error, ErrorKind};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

pub const BLOCK: usize = 4096;
pub const LAYERS: usize = 40;
pub const EXPERTS: usize = 256;
pub const VOCAB: usize = 248_320;
pub const HIDDEN: usize = 2048;
pub const INNER: usize = 512;
/// The gate matrix, and also the up matrix, of one expert.
pub const GATE_BYTES: usize = BOOKS + INNER * book_row_bytes(HIDDEN);
pub const DOWN_BYTES: usize = BOOKS + HIDDEN * book_row_bytes(INNER);
/// Gate, up, and down, then zeros up to the block limit.
pub const EXPERT_BYTES: usize = (2 * GATE_BYTES + DOWN_BYTES).next_multiple_of(BLOCK);
/// 2,048 codes, then 16 scales.
pub const EMBEDDING_BYTES: usize = HIDDEN + HIDDEN / Q8_BLOCK * 4;
pub const ENGRAM_ROWS: u64 = 160_003_584;
pub const ENGRAM_WIDTH: usize = 128;
/// 32 values with 4 bits: an f16 scale, then 16 bytes. The low half of byte `i` is value `i`, the high half is value `16 + i`.
pub const NIBBLES_BYTES: usize = 18;
pub const ENGRAM_BYTES: usize = ENGRAM_WIDTH / Q4_COLS * NIBBLES_BYTES;
const ENGRAM_PER_BLOCK: u64 = (BLOCK / ENGRAM_BYTES) as u64;

const MAGIC: &[u8; 4] = b"PMOE";
const VERSION: u32 = 2;
const HEADER_BYTES: u64 = 1 << 20;
const ALIGN: u64 = 64;
pub const TOKENIZER: &str = "tokenizer.json";
const MAX_RESIDENT: u64 = 1 << 40;

const _: () = assert!(EXPERT_BYTES % BLOCK == 0);

pub struct Tensor {
    pub kind: String,
    pub shape: Vec<usize>,
    /// Offset in the resident section.
    pub offset: u64,
    /// Offset of the f32 scales in the resident section, for `q8`.
    pub scales: u64,
}

impl Tensor {
    fn new(kind: &str, shape: Vec<usize>) -> Tensor {
        Tensor { kind: kind.into(), shape, offset: 0, scales: 0 }
    }
    pub fn f32(shape: Vec<usize>) -> Tensor {
        Tensor::new("f32", shape)
    }
    pub fn q8(shape: Vec<usize>) -> Tensor {
        Tensor::new("q8", shape)
    }
    /// 4-bit weights with the levels `LINEAR` (`q4`) or `CURVED` (`iq4`).
    pub fn q4(curved: bool, shape: Vec<usize>) -> Tensor {
        Tensor::new(if curved { "iq4" } else { "q4" }, shape)
    }
    pub fn i64(shape: Vec<usize>) -> Tensor {
        Tensor::new("i64", shape)
    }
    pub fn bytes_of_file(len: usize) -> Tensor {
        Tensor::new("u8", vec![len])
    }
    pub fn count(&self) -> usize {
        self.shape.iter().product()
    }

    /// Checks an entry from a file. `Resident` makes slices from these values without more checks.
    fn fits(&self, len: u64) -> Option<bool> {
        let count = self.shape.iter().try_fold(1u64, |n, d| n.checked_mul(*d as u64))?;
        let inside = |offset: u64, bytes: u64| Some(offset % ALIGN == 0 && offset.checked_add(bytes)? <= len);
        match self.kind.as_str() {
            "u8" => inside(self.offset, count),
            "f32" => inside(self.offset, count.checked_mul(4)?),
            "i64" => inside(self.offset, count.checked_mul(8)?),
            "q8" => {
                let blocks = self.shape.len() == 2 && self.shape[1] > 0 && self.shape[1] % Q8_BLOCK == 0;
                Some(blocks && inside(self.offset, count)? && inside(self.scales, count / Q8_BLOCK as u64 * 4)?)
            }
            "q4" | "iq4" => {
                let blocks = self.shape.len() == 2 && self.shape[0] % 4 == 0 && self.shape[1] % Q4_COLS == 0;
                Some(blocks && inside(self.offset, count / (4 * Q4_COLS) as u64 * Q4_BLOCK as u64)?)
            }
            _ => None,
        }
    }
    fn bytes(&self) -> usize {
        match self.kind.as_str() {
            "q8" | "u8" => self.count(),
            "f32" => self.count() * 4,
            "q4" | "iq4" => self.count() / (4 * Q4_COLS) * Q4_BLOCK,
            _ => self.count() * 8,
        }
    }
}

pub struct Header {
    pub revision: String,
    pub tensors: BTreeMap<String, Tensor>,
    pub resident: u64,
    pub embedding: u64,
    pub experts: u64,
    pub engram: u64,
    pub file_len: u64,
}

impl Header {
    pub fn new(revision: String, tensors: Vec<(String, Tensor)>) -> Header {
        let mut tensors: BTreeMap<_, _> = tensors.into_iter().collect();
        let mut end = 0;
        for t in tensors.values_mut() {
            t.offset = end;
            end = (end + t.bytes() as u64).next_multiple_of(ALIGN);
            if t.kind == "q8" {
                t.scales = end;
                end = (end + (t.count() / Q8_BLOCK * 4) as u64).next_multiple_of(ALIGN);
            }
        }
        Header::with_sections(revision, tensors, end)
    }

    fn with_sections(revision: String, tensors: BTreeMap<String, Tensor>, resident_len: u64) -> Header {
        let block = BLOCK as u64;
        let resident = HEADER_BYTES;
        let embedding = (resident + resident_len).next_multiple_of(block);
        let experts = (embedding + (VOCAB * EMBEDDING_BYTES) as u64).next_multiple_of(block);
        let engram = experts + (LAYERS * EXPERTS * EXPERT_BYTES) as u64;
        let file_len = engram + ENGRAM_ROWS.div_ceil(ENGRAM_PER_BLOCK) * block;
        Header { revision, tensors, resident, embedding, experts, engram, file_len }
    }

    fn resident_len(&self) -> u64 {
        self.embedding - self.resident
    }
}

/// Makes the file and writes its header. The caller writes the sections.
pub fn create(path: &Path, header: &Header) -> io::Result<File> {
    let tensors: serde_json::Map<String, Value> = header
        .tensors
        .iter()
        .map(|(n, t)| (n.clone(), json!({"kind": t.kind, "shape": t.shape, "offset": t.offset, "scales": t.scales})))
        .collect();
    let text =
        json!({"revision": header.revision, "resident_len": header.resident_len(), "tensors": tensors}).to_string();
    assert!(text.len() as u64 + 16 <= HEADER_BYTES);
    let mut bytes = MAGIC.to_vec();
    bytes.extend(VERSION.to_le_bytes());
    bytes.extend((text.len() as u64).to_le_bytes());
    bytes.extend(text.as_bytes());
    let file = File::create(path)?;
    file.write_all_at(&bytes, 0)?;
    Ok(file)
}

pub struct ModelFile {
    pub path: PathBuf,
    pub header: Header,
    file: File,
}

fn invalid(message: &str) -> Error {
    Error::new(ErrorKind::InvalidData, message)
}

impl ModelFile {
    pub fn open(path: &Path) -> io::Result<ModelFile> {
        let file = File::open(path)?;
        let mut start = [0; 16];
        file.read_exact_at(&mut start, 0)?;
        if &start[..4] != MAGIC {
            return Err(invalid("this is not a pocket-moe model file"));
        }
        if start[4..8] != VERSION.to_le_bytes() {
            return Err(invalid("the version of the model file is not supported; make the file again with `pack`"));
        }
        let len = u64::from_le_bytes(start[8..].try_into().unwrap());
        if len > HEADER_BYTES - 16 {
            return Err(invalid("the header of the model file is damaged"));
        }
        let mut text = vec![0; len as usize];
        file.read_exact_at(&mut text, 16)?;
        let header = parse(&text).ok_or_else(|| invalid("the header of the model file is damaged"))?;
        let found = file.metadata()?.len();
        if found != header.file_len {
            return Err(invalid(&format!("the model file is incomplete: {found} of {} bytes", header.file_len)));
        }
        Ok(ModelFile { path: path.into(), header, file })
    }

    pub fn expert_offset(&self, layer: usize, expert: usize) -> u64 {
        self.header.experts + ((layer * EXPERTS + expert) * EXPERT_BYTES) as u64
    }

    /// Offset of the disk block that holds a row, and the position of the row in this block.
    pub fn engram_location(&self, row: u64) -> (u64, usize) {
        let block = self.header.engram + row / ENGRAM_PER_BLOCK * BLOCK as u64;
        (block, (row % ENGRAM_PER_BLOCK) as usize * ENGRAM_BYTES)
    }

    pub fn embedding_offset(&self, token: u32) -> u64 {
        self.header.embedding + token as u64 * EMBEDDING_BYTES as u64
    }

    pub fn read(&self, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        let mut bytes = vec![0; len];
        self.file.read_exact_at(&mut bytes, offset)?;
        Ok(bytes)
    }

    /// The `tokenizer.json` of the pack.
    pub fn tokenizer(&self) -> io::Result<Vec<u8>> {
        let t = self.header.tensors.get(TOKENIZER).ok_or_else(|| invalid("the model file has no tokenizer"))?;
        self.read(self.header.resident + t.offset, t.count())
    }

    pub fn load_resident(&self) -> io::Result<Resident> {
        let mut data = vec![0u64; self.header.resident_len() as usize / 8];
        // SAFETY: any bytes are a valid u64, and the length is the same.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<u8>(), data.len() * 8) };
        self.file.read_exact_at(bytes, self.header.resident)?;
        let tensors = self.header.tensors.iter();
        let tensors =
            tensors.map(|(n, t)| (n.clone(), Tensor { kind: t.kind.clone(), shape: t.shape.clone(), ..*t })).collect();
        Ok(Resident { data, tensors })
    }
}

fn parse(text: &[u8]) -> Option<Header> {
    let v: Value = serde_json::from_slice(text).ok()?;
    let mut tensors = BTreeMap::new();
    for (name, t) in v["tensors"].as_object()? {
        let shape = t["shape"].as_array()?.iter().map(|d| Some(d.as_u64()? as usize)).collect::<Option<_>>()?;
        let mut tensor = Tensor::new(t["kind"].as_str()?, shape);
        tensor.offset = t["offset"].as_u64()?;
        tensor.scales = t["scales"].as_u64()?;
        tensors.insert(name.clone(), tensor);
    }
    let resident_len = v["resident_len"].as_u64().filter(|len| *len <= MAX_RESIDENT)?;
    let inside = |t: &Tensor| t.fits(resident_len).unwrap_or(false);
    tensors
        .values()
        .all(inside)
        .then(|| Header::with_sections(v["revision"].as_str().unwrap_or_default().into(), tensors, resident_len))
}

/// All tensors that stay in memory.
pub struct Resident {
    data: Vec<u64>,
    tensors: BTreeMap<String, Tensor>,
}

impl Resident {
    fn tensor(&self, name: &str, kind: &str) -> &Tensor {
        let t = self.tensors.get(name).unwrap_or_else(|| panic!("the model file has no tensor {name}"));
        assert_eq!(t.kind, kind, "{name}");
        t
    }

    fn slice<T>(&self, offset: u64, count: usize) -> &[T] {
        // SAFETY: `Tensor::fits` checked the range and the alignment, and T is u8, i8, f32, or i64.
        unsafe { std::slice::from_raw_parts(self.data.as_ptr().cast::<u8>().add(offset as usize).cast(), count) }
    }

    pub fn matrix(&self, name: &str) -> Matrix<'_> {
        let t = self.tensors.get(name).unwrap_or_else(|| panic!("the model file has no tensor {name}"));
        let q4 = |levels| Matrix::Q4(Q4 { blocks: self.slice(t.offset, t.bytes()), cols: t.shape[1], levels });
        match t.kind.as_str() {
            "q8" => Matrix::Q8(Q8 {
                codes: self.slice(t.offset, t.count()),
                scales: self.slice(t.scales, t.count() / Q8_BLOCK),
                cols: t.shape[1],
            }),
            "q4" => q4(&LINEAR),
            "iq4" => q4(&CURVED),
            kind => panic!("{name} has the kind {kind}"),
        }
    }

    pub fn f32(&self, name: &str) -> &[f32] {
        let t = self.tensor(name, "f32");
        self.slice(t.offset, t.count())
    }

    pub fn i64(&self, name: &str) -> &[i64] {
        let t = self.tensor(name, "i64");
        self.slice(t.offset, t.count())
    }
}
