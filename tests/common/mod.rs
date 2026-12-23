#![allow(dead_code)]

use pocket_moe::format::ModelFile;
use serde_json::Value;
use std::collections::HashMap;

pub const MODEL: &str = ".tmp/model.pmoe";

/// One file that `tools/reference.py` made.
pub struct Reference {
    bytes: Vec<u8>,
    start: usize,
    header: HashMap<String, Value>,
}

impl Reference {
    pub fn open(name: &str) -> Reference {
        let path = format!(".tmp/reference/{name}.safetensors");
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header = serde_json::from_slice(&bytes[8..8 + len]).unwrap();
        Reference { bytes, start: 8 + len, header }
    }

    fn words(&self, name: &str, kind: &str) -> Vec<[u8; 4]> {
        let v = self.header.get(name).unwrap_or_else(|| panic!("the reference has no {name}"));
        assert_eq!(v["dtype"], kind, "{name}");
        let at = |i: usize| self.start + v["data_offsets"][i].as_u64().unwrap() as usize;
        self.bytes[at(0)..at(1)].as_chunks().0.to_vec()
    }

    pub fn f32(&self, name: &str) -> Vec<f32> {
        self.words(name, "F32").into_iter().map(f32::from_le_bytes).collect()
    }

    pub fn i32(&self, name: &str) -> Vec<i32> {
        self.words(name, "I32").into_iter().map(i32::from_le_bytes).collect()
    }

    pub fn u32(&self, name: &str) -> Vec<u32> {
        self.words(name, "U32").into_iter().map(u32::from_le_bytes).collect()
    }
}

pub fn model_file() -> ModelFile {
    ModelFile::open(MODEL.as_ref()).unwrap()
}

/// Length of the difference divided by the length of the correct value.
pub fn relative_error(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let square = |v: f64| v * v;
    let difference: f64 = got.iter().zip(want).map(|(a, b)| square(*a as f64 - *b as f64)).sum();
    let size: f64 = want.iter().map(|v| square(*v as f64)).sum();
    (difference / size).sqrt()
}
