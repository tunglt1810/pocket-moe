//! Files of the bot. Each write makes a new file and then renames it, so a power loss keeps the old one.

use serde::Serialize;
use serde::de::DeserializeOwned;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Error, ErrorKind, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

#[derive(Clone)]
pub struct Store {
    dir: PathBuf,
}

impl Store {
    pub fn new(dir: &Path) -> Store {
        Store { dir: dir.into() }
    }

    /// `None` if the file does not exist.
    pub fn read<T: DeserializeOwned>(&self, name: &str) -> io::Result<Option<T>> {
        let text = match fs::read(self.dir.join(name)) {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            text => text?,
        };
        // The message of `serde_json` can contain a part of a key.
        let incorrect = |e: serde_json::Error| {
            let place = format!("{name} is not correct at line {}, column {}", e.line(), e.column());
            Error::new(ErrorKind::InvalidData, place)
        };
        serde_json::from_slice(&text).map(Some).map_err(incorrect)
    }

    pub fn write<T: Serialize>(&self, name: &str, value: &T) -> io::Result<()> {
        let new = self.dir.join(format!("{name}.new"));
        // An old file can have other permissions.
        let _ = fs::remove_file(&new);
        let mut file = OpenOptions::new().write(true).create_new(true).mode(0o600).open(&new)?;
        file.write_all(&serde_json::to_vec_pretty(value)?)?;
        file.sync_all()?;
        fs::rename(&new, self.dir.join(name))?;
        File::open(&self.dir)?.sync_all()
    }

    pub fn append<T: Serialize>(&self, name: &str, value: &T) -> io::Result<()> {
        let mut line = serde_json::to_vec(value)?;
        line.push(b'\n');
        let mut file = OpenOptions::new().append(true).create(true).mode(0o600).open(self.dir.join(name))?;
        file.write_all(&line)?;
        file.sync_all()
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    /// An empty folder for one test
    pub fn folder(name: &str) -> PathBuf {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/bot-tests").join(name);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn keeps_a_value() {
        let dir = folder("keeps_a_value");
        let store = Store::new(&dir);
        assert_eq!(store.read::<Vec<u32>>("a.json").unwrap(), None);
        store.write("a.json", &[1, 2]).unwrap();
        store.write("a.json", &[3]).unwrap();
        assert_eq!(store.read::<Vec<u32>>("a.json").unwrap(), Some(vec![3]));
        assert_eq!(fs::metadata(dir.join("a.json")).unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
    }

    #[test]
    fn a_stop_during_a_write_keeps_the_old_file() {
        let dir = folder("a_stop_during_a_write");
        let store = Store::new(&dir);
        store.write("a.json", &[1]).unwrap();
        fs::write(dir.join("a.json.new"), "[2,").unwrap();
        assert_eq!(store.read::<Vec<u32>>("a.json").unwrap(), Some(vec![1]));
        store.write("a.json", &[3]).unwrap();
        assert_eq!(store.read::<Vec<u32>>("a.json").unwrap(), Some(vec![3]));
    }

    #[test]
    fn the_error_does_not_show_the_content() {
        let dir = folder("the_error_does_not_show");
        fs::write(dir.join("a.json"), "{\"key\": secret-text}").unwrap();
        let error = Store::new(&dir).read::<serde_json::Value>("a.json").unwrap_err().to_string();
        assert_eq!(error, "a.json is not correct at line 1, column 9");
    }

    #[test]
    fn appends_lines() {
        let dir = folder("appends_lines");
        let store = Store::new(&dir);
        store.append("a.jsonl", &"one\ntwo").unwrap();
        store.append("a.jsonl", &3).unwrap();
        assert_eq!(fs::read_to_string(dir.join("a.jsonl")).unwrap(), "\"one\\ntwo\"\n3\n");
    }
}
