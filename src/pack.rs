//! Conversion from the published files to the model file.

use crate::format::*;
use crate::kernels::{ACT_BLOCK, BOOKS, CURVED, LINEAR, Q4_BLOCK, Q4_COLS, Q8_BLOCK, book_row_bytes, f16_to_f32};
use crate::store::unpack_nibbles;
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Error, Read};
use std::os::unix::fs::FileExt;
use std::path::Path;

const REVISION: &str = "6bf182da8b0b9516ac30a249721630d3e9245f40";
/// The first file that has a tensor is used, as `manifest.json` requires.
const SHARED: [&str; 5] =
    ["router-e256.gguf", "d4-hc.gguf", "d-qkv-iq4.gguf", "nord-mtp-h4s300.gguf", "trunk-slim.gguf"];
const EXPERT_FILE: &str = "qwen4-experts-nvq2-v3hi.nvq";
/// The tokens that the MTP layer can guess.
const VOCABULARY_FILE: &str = "nord-draft-vocab.bin";
const HEAD: &str = "output.weight";
const DRAFT_HEAD: &str = "draft_output.weight";
const EMBEDDING: &str = "token_embd.weight";
const ENGRAM: &str = "per_layer_token_embd.weight";
const LISTS: &str = "qwen4exp.ple.";
const BLOCK_COLS: usize = 32;

const F32: u32 = 0;
const Q4_0: u32 = 2;
const Q4_1: u32 = 3;
const Q8_0: u32 = 8;
const IQ4_NL: u32 = 20;
const BF16: u32 = 30;

fn damaged(what: &str) -> Error {
    Error::other(format!("the source files are damaged: {what}"))
}

struct Entry {
    kind: u32,
    /// Rows, then columns.
    shape: Vec<usize>,
    offset: u64,
}

impl Entry {
    fn row_bytes(&self) -> io::Result<usize> {
        let cols = *self.shape.last().unwrap();
        Ok(match self.kind {
            F32 => cols * 4,
            BF16 => cols * 2,
            Q4_0 | IQ4_NL => cols / BLOCK_COLS * NIBBLES_BYTES,
            Q4_1 => cols / BLOCK_COLS * 20,
            Q8_0 => cols / BLOCK_COLS * 34,
            kind => return Err(damaged(&format!("the tensor type {kind} is not known"))),
        })
    }
}

/// One GGUF file.
pub struct Gguf {
    file: File,
    tensors: HashMap<String, Entry>,
    lists: HashMap<String, Vec<i64>>,
}

struct Reader(BufReader<File>, u64);

impl Reader {
    fn bytes(&mut self, len: u64) -> io::Result<Vec<u8>> {
        let mut out = vec![];
        self.1 += len;
        self.0.by_ref().take(len).read_to_end(&mut out)?;
        if out.len() as u64 == len { Ok(out) } else { Err(damaged("a header is too short")) }
    }
    fn int(&mut self, len: u64) -> io::Result<u64> {
        let mut bytes = self.bytes(len)?;
        bytes.resize(8, 0);
        Ok(u64::from_le_bytes(bytes.try_into().unwrap()))
    }
    fn text(&mut self) -> io::Result<String> {
        let len = self.int(8)?;
        String::from_utf8(self.bytes(len)?).map_err(|_| damaged("a name"))
    }
    /// Reads a value, and returns it if it is a list of integers.
    fn value(&mut self, kind: u64) -> io::Result<Vec<i64>> {
        let size = |kind| match kind {
            0 | 1 | 7 => Ok(1),
            2 | 3 => Ok(2),
            4..=6 => Ok(4),
            10..=12 => Ok(8),
            _ => Err(damaged("a value type")),
        };
        match kind {
            8 => drop(self.text()?),
            9 => {
                let (kind, count) = (self.int(4)?, self.int(8)?);
                if kind == 8 {
                    (0..count).try_for_each(|_| self.text().map(drop))?;
                } else {
                    let size = size(kind)?;
                    return (0..count).map(|_| Ok(self.int(size)? as i64)).collect();
                }
            }
            _ => drop(self.bytes(size(kind)?)?),
        }
        Ok(vec![])
    }
}

impl Gguf {
    pub fn open(path: &Path) -> io::Result<Gguf> {
        let file = File::open(path)?;
        let mut r = Reader(BufReader::new(file.try_clone()?), 0);
        if r.bytes(8)? != *b"GGUF\x03\0\0\0" {
            return Err(damaged(&path.display().to_string()));
        }
        let (count, values) = (r.int(8)?, r.int(8)?);
        let mut lists = HashMap::new();
        for _ in 0..values {
            let (name, kind) = (r.text()?, r.int(4)?);
            let list = r.value(kind)?;
            if let Some(name) = name.strip_prefix(LISTS) {
                lists.insert(name.to_string(), list);
            }
        }
        let mut tensors = HashMap::new();
        for _ in 0..count {
            let (name, dims) = (r.text()?, r.int(4)?);
            // GGUF gives the columns first.
            let mut shape = (0..dims).map(|_| Ok(r.int(8)? as usize)).collect::<io::Result<Vec<_>>>()?;
            shape.reverse();
            tensors.insert(name, Entry { kind: r.int(4)? as u32, shape, offset: r.int(8)? });
        }
        let start = r.1.next_multiple_of(32);
        tensors.values_mut().for_each(|t| t.offset += start);
        Ok(Gguf { file, tensors, lists })
    }

    fn rows(&self, name: &str, first: usize, count: usize) -> io::Result<Vec<u8>> {
        let t = self.tensors.get(name).ok_or_else(|| damaged(name))?;
        let size = t.row_bytes()?;
        let mut bytes = vec![0; count * size];
        self.file.read_exact_at(&mut bytes, t.offset + (first * size) as u64)?;
        Ok(bytes)
    }

    /// Rows of a tensor in f32.
    pub fn values(&self, name: &str, first: usize, count: usize) -> io::Result<Vec<f32>> {
        let bytes = self.rows(name, first, count)?;
        let kind = self.tensors[name].kind;
        let f16 = |b: &[u8]| f16_to_f32([b[0], b[1]]);
        let nibbles = |b: &[u8], levels| {
            let mut out = [0.0; BLOCK_COLS];
            unpack_nibbles(b, levels, &mut out);
            out
        };
        Ok(match kind {
            F32 => bytes.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
            BF16 => bytes.as_chunks().0.iter().map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16)).collect(),
            Q4_0 => bytes.chunks(NIBBLES_BYTES).flat_map(|b| nibbles(b, &LINEAR)).collect(),
            IQ4_NL => bytes.chunks(NIBBLES_BYTES).flat_map(|b| nibbles(b, &CURVED)).collect(),
            Q4_1 => {
                let value = |b: &[u8], i: usize| (b[4 + i % 16] >> (i / 16 * 4) & 15) as f32 * f16(b) + f16(&b[2..]);
                bytes.chunks(20).flat_map(|b| std::array::from_fn::<_, BLOCK_COLS, _>(|i| value(b, i))).collect()
            }
            _ => bytes.chunks(34).flat_map(|b| b[2..].iter().map(|c| *c as i8 as f32 * f16(b))).collect(),
        })
    }
}

/// Puts four rows of 32 values side by side, as `Q4` requires.
pub fn interleave(rows: &[u8], cols: usize) -> Vec<u8> {
    let row = cols / Q4_COLS * NIBBLES_BYTES;
    let mut out = vec![0; rows.len()];
    for (rows, out) in rows.chunks(4 * row).zip(out.chunks_mut(4 * row)) {
        for (i, byte) in rows.iter().enumerate() {
            let (r, block, at) = (i / row, i % row / NIBBLES_BYTES, i % NIBBLES_BYTES);
            let place = if at < 2 { 2 * r + at } else { 8 + (at - 2) / 4 * 16 + 4 * r + (at - 2) % 4 };
            out[block * Q4_BLOCK + place] = *byte;
        }
    }
    out
}

/// 8-bit codes, and one scale for each block of 128.
fn to_q8(values: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let scale = |b: &[f32]| b.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
    let scales: Vec<f32> = values.chunks(Q8_BLOCK).map(scale).collect();
    let code = |v: f32, s: f32| if s > 0.0 { (v / s).round() as i8 as u8 } else { 0 };
    let codes = values.chunks(Q8_BLOCK).zip(&scales).flat_map(|(b, s)| b.iter().map(move |v| code(*v, *s)));
    (codes.collect(), scales)
}

/// Rows and columns. The experts of the MTP layer become one matrix.
fn matrix_shape(shape: &[usize]) -> Vec<usize> {
    let (cols, rows) = shape.split_last().unwrap();
    vec![rows.iter().product(), *cols]
}

/// The matrices with few rows become 8-bit tensors. These tensors are a very small part of the reads.
fn tensor(name: &str, t: &Entry) -> Tensor {
    let cols = *t.shape.last().unwrap();
    match t.kind {
        Q4_0 | IQ4_NL => Tensor::q4(t.kind == IQ4_NL, matrix_shape(&t.shape)),
        F32 => Tensor::f32(t.shape.clone()),
        _ if name.ends_with(".weight") && cols % ACT_BLOCK == 0 => Tensor::q8(t.shape.clone()),
        _ => Tensor::f32(t.shape.clone()),
    }
}

/// Writes the model file. An interrupted run leaves only a `.partial` file.
pub fn pack(dir: &Path, out: &Path) -> io::Result<()> {
    let files = SHARED.iter().map(|name| Gguf::open(&dir.join(name))).collect::<io::Result<Vec<_>>>()?;
    let find = |name: &str| files.iter().find(|f| f.tensors.contains_key(name)).ok_or_else(|| damaged(name));
    let mut tensors: Vec<(String, Tensor)> = vec![];
    // In reverse, so that the entry of the first file is the last one, and `Header::new` keeps it.
    for (name, t) in files.iter().rev().flat_map(|f| &f.tensors) {
        if name != EMBEDDING && name != ENGRAM {
            tensors.push((name.clone(), tensor(name, t)));
        }
    }
    let lists: Vec<_> = files.iter().flat_map(|f| &f.lists).map(|(n, v)| (format!("ple.{n}"), v)).collect();
    tensors.extend(lists.iter().map(|(n, v)| (n.clone(), Tensor::i64(vec![v.len()]))));
    let vocabulary = std::fs::read(dir.join(VOCABULARY_FILE))?;
    let vocabulary: Vec<i64> = vocabulary.as_chunks().0.iter().map(|b| u32::from_le_bytes(*b) as i64).collect();
    tensors.push(("draft_vocabulary".into(), Tensor::i64(vec![vocabulary.len()])));
    let curved = find(HEAD)?.tensors[HEAD].kind == IQ4_NL;
    tensors.push((DRAFT_HEAD.into(), Tensor::q4(curved, vec![vocabulary.len(), HIDDEN])));
    let tokenizer = std::fs::read(dir.join(TOKENIZER))?;
    tensors.push((TOKENIZER.into(), Tensor::bytes_of_file(tokenizer.len())));
    let header = Header::new(REVISION.into(), tensors);
    let mut partial = out.as_os_str().to_owned();
    partial.push(".partial");
    let file = create(partial.as_ref(), &header)?;
    file.set_len(header.file_len)?;

    file.write_all_at(&tokenizer, header.resident + header.tensors[TOKENIZER].offset)?;
    for (name, list) in lists.iter().map(|(n, v)| (n.as_str(), *v)).chain([("draft_vocabulary", &vocabulary)]) {
        let bytes: Vec<u8> = list.iter().flat_map(|v| v.to_le_bytes()).collect();
        file.write_all_at(&bytes, header.resident + header.tensors[name].offset)?;
    }
    let head = vocabulary.iter().map(|t| find(HEAD)?.rows(HEAD, *t as usize, 1)).collect::<io::Result<Vec<_>>>()?;
    file.write_all_at(&interleave(&head.concat(), HIDDEN), header.resident + header.tensors[DRAFT_HEAD].offset)?;
    for (name, t) in header.tensors.iter().filter(|(n, t)| t.kind != "u8" && t.kind != "i64" && *n != DRAFT_HEAD) {
        let (source, at) = (find(name)?, header.resident + t.offset);
        let cols = *t.shape.last().unwrap();
        let rows = t.count() / cols;
        match t.kind.as_str() {
            "q8" => {
                let (codes, scales) = to_q8(&source.values(name, 0, rows)?);
                file.write_all_at(&codes, at)?;
                file.write_all_at(&le_bytes(&scales), header.resident + t.scales)?;
            }
            "f32" => file.write_all_at(&le_bytes(&source.values(name, 0, rows)?), at)?,
            _ => file.write_all_at(&interleave(&source.rows(name, 0, rows)?, cols), at)?,
        }
    }

    const EACH: usize = 4096;
    let source = find(EMBEDDING)?;
    for first in (0..VOCAB).step_by(EACH) {
        let values = source.values(EMBEDDING, first, EACH.min(VOCAB - first))?;
        let rows = values.chunks(HIDDEN).map(to_q8);
        let bytes: Vec<u8> = rows.flat_map(|(codes, scales)| [codes, le_bytes(&scales)].concat()).collect();
        file.write_all_at(&bytes, header.embedding + (first * EMBEDDING_BYTES) as u64)?;
    }
    write_experts(&File::open(dir.join(EXPERT_FILE))?, &header, &file)?;

    let source = find(ENGRAM)?;
    if source.tensors[ENGRAM].kind != IQ4_NL {
        return Err(damaged(ENGRAM));
    }
    let (rows, per_block) = (ENGRAM_ROWS as usize, BLOCK / ENGRAM_BYTES);
    let each = EACH * per_block;
    for first in (0..rows).step_by(each) {
        let bytes = source.rows(ENGRAM, first, each.min(rows - first))?;
        let mut blocks = vec![0; bytes.len().div_ceil(per_block * ENGRAM_BYTES) * BLOCK];
        for (block, rows) in blocks.chunks_mut(BLOCK).zip(bytes.chunks(per_block * ENGRAM_BYTES)) {
            block[..rows.len()].copy_from_slice(rows);
        }
        file.write_all_at(&blocks, header.engram + (first / per_block * BLOCK) as u64)?;
    }
    file.sync_all()?;
    std::fs::rename(&partial, out)
}

/// The source has all gate matrices of a layer, then all up matrices, then all down matrices.
fn write_experts(source: &File, header: &Header, file: &File) -> io::Result<()> {
    let mut table = vec![0; 16 + LAYERS * 3 * 24];
    source.read_exact_at(&mut table, 0)?;
    let word = |at: usize| u32::from_le_bytes(table[at..at + 4].try_into().unwrap()) as usize;
    if table[..4] != *b"NVQ2" || [word(4), word(8), word(12)] != [1, LAYERS, EXPERTS] {
        return Err(damaged(EXPERT_FILE));
    }
    for layer in 0..LAYERS {
        let mut records = vec![0; EXPERTS * EXPERT_BYTES];
        for (i, (rows, cols)) in [(INNER, HIDDEN), (INNER, HIDDEN), (HIDDEN, INNER)].into_iter().enumerate() {
            let at = 16 + (layer * 3 + i) * 24;
            let long = |at: usize| u64::from_le_bytes(table[at..at + 8].try_into().unwrap());
            let size = BOOKS + rows * book_row_bytes(cols);
            if [word(at), word(at + 4), long(at + 16) as usize] != [rows, cols, size] {
                return Err(damaged(EXPERT_FILE));
            }
            let mut bytes = vec![0; EXPERTS * size];
            source.read_exact_at(&mut bytes, long(at + 8))?;
            for (record, bytes) in records.chunks_mut(EXPERT_BYTES).zip(bytes.chunks(size)) {
                record[i * GATE_BYTES..][..size].copy_from_slice(bytes);
            }
        }
        file.write_all_at(&records, header.experts + (layer * EXPERTS * EXPERT_BYTES) as u64)?;
    }
    Ok(())
}

fn le_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
