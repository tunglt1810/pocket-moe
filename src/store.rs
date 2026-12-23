//! Reads from flash, and the cache of experts in memory.

use crate::format::*;
use crate::kernels::{CURVED, Q4_COLS, Q8_BLOCK, f16_to_f32};
use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::fs::File;
use std::io::{self, Error, ErrorKind};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

/// One layer in use and one layer in prefetch must fit.
pub const MIN_EXPERTS: usize = 2 * EXPERTS;

#[derive(Clone, Copy, Default, Debug)]
pub struct StoreStats {
    pub hits: u64,
    pub misses: u64,
    pub bytes_read: u64,
    pub cached: usize,
}

/// Memory at a block limit, as direct I/O requires.
struct Blocks {
    ptr: *mut u8,
    len: usize,
}
// SAFETY: the owner controls all access to the memory.
unsafe impl Send for Blocks {}
unsafe impl Sync for Blocks {}

impl Blocks {
    fn new(len: usize) -> Blocks {
        let layout = Layout::from_size_align(len, BLOCK).unwrap();
        // SAFETY: callers use a size above zero.
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            handle_alloc_error(layout);
        }
        Blocks { ptr, len }
    }
    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the range is one allocation, and `&mut self` is exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for Blocks {
    fn drop(&mut self) {
        // SAFETY: `new` used the same layout.
        unsafe { dealloc(self.ptr, Layout::from_size_align(self.len, BLOCK).unwrap()) }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Status {
    Empty,
    Loading,
    Ready,
    Failed,
}

#[derive(Clone, Copy)]
struct Slot {
    key: usize,
    status: Status,
    /// The slot keeps its expert while this is above zero.
    pins: u32,
    last_use: u64,
}

struct Cache {
    slots: Vec<Slot>,
    slot_of: Vec<Option<u32>>,
    /// The number of slot uses until now.
    clock: u64,
    /// The layer that `prefetch` pinned.
    prefetched: Option<(usize, Vec<u32>)>,
    stats: StoreStats,
}

struct Shared {
    cache: Mutex<Cache>,
    changed: Condvar,
    memory: Blocks,
    experts: u64,
}

type Task = Box<dyn FnOnce(&File) + Send>;

/// Experts that `begin` pinned.
#[must_use]
pub struct Wanted {
    layer: usize,
    pinned: Vec<(u8, u32)>,
}

pub struct Store {
    shared: Arc<Shared>,
    tasks: Option<Sender<Task>>,
    readers: Vec<thread::JoinHandle<()>>,
    engram: u64,
    embedding: u64,
}

fn open_direct(path: &Path) -> io::Result<File> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        const O_DIRECT: i32 = 0x10000; // the value for aarch64
        std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(path)
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        unsafe extern "C" {
            fn fcntl(fd: i32, command: i32, ...) -> i32;
        }
        const F_NOCACHE: i32 = 48;
        let file = File::open(path)?;
        // SAFETY: the descriptor is open, and F_NOCACHE takes one integer.
        if unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1) } == -1 {
            return Err(Error::last_os_error());
        }
        Ok(file)
    }
}

impl Cache {
    fn pin(&mut self, slot: u32) {
        self.clock += 1;
        let s = &mut self.slots[slot as usize];
        s.pins += 1;
        s.last_use = self.clock;
    }

    /// Takes the slot of the least recent expert, and pins it for `key`.
    fn claim(&mut self, key: usize) -> Option<u32> {
        let free = self.slots.iter().enumerate().filter(|(_, s)| s.pins == 0 && s.status != Status::Loading);
        let (index, _) = free.min_by_key(|(_, s)| s.last_use)?;
        let old = self.slots[index];
        if old.status != Status::Empty && self.slot_of[old.key] == Some(index as u32) {
            self.slot_of[old.key] = None;
        }
        self.slots[index] = Slot { key, status: Status::Loading, pins: 0, last_use: 0 };
        self.slot_of[key] = Some(index as u32);
        self.pin(index as u32);
        Some(index as u32)
    }

    fn unpin(&mut self, slot: u32) {
        self.slots[slot as usize].pins -= 1;
        self.forget_failed(slot);
    }

    /// Without this, a later request for the expert gets the old error and not a new read.
    fn forget_failed(&mut self, slot: u32) {
        let s = &mut self.slots[slot as usize];
        if s.status == Status::Failed && s.pins == 0 {
            s.status = Status::Empty;
            s.last_use = 0;
            let key = s.key;
            if self.slot_of[key] == Some(slot) {
                self.slot_of[key] = None;
            }
        }
    }
}

impl Store {
    pub fn new(file: &ModelFile, cache_bytes: usize, readers: usize) -> io::Result<Store> {
        let slots = (cache_bytes / EXPERT_BYTES).min(LAYERS * EXPERTS);
        if slots < MIN_EXPERTS {
            let min = (MIN_EXPERTS * EXPERT_BYTES).div_ceil(1_000_000);
            return Err(Error::new(ErrorKind::InvalidInput, format!("the expert cache needs {min} MB or more")));
        }
        let shared = Arc::new(Shared {
            cache: Mutex::new(Cache {
                slots: vec![Slot { key: 0, status: Status::Empty, pins: 0, last_use: 0 }; slots],
                slot_of: vec![None; LAYERS * EXPERTS],
                clock: 0,
                prefetched: None,
                stats: StoreStats::default(),
            }),
            changed: Condvar::new(),
            memory: Blocks::new(slots * EXPERT_BYTES),
            experts: file.header.experts,
        });
        let (tasks, queue) = channel::<Task>();
        let queue = Arc::new(Mutex::new(queue));
        let readers = (0..readers)
            .map(|_| {
                let (file, queue) = (open_direct(&file.path)?, queue.clone());
                Ok(thread::spawn(move || read_tasks(&file, &queue)))
            })
            .collect::<io::Result<_>>()?;
        let (engram, embedding) = (file.header.engram, file.header.embedding);
        Ok(Store { shared, tasks: Some(tasks), readers, engram, embedding })
    }

    fn send(&self, task: Task) {
        self.tasks.as_ref().unwrap().send(task).expect("the reader threads run as long as the store");
    }

    fn load(&self, key: usize, slot: u32) {
        let shared = self.shared.clone();
        self.send(Box::new(move |file| {
            // SAFETY: the slot has the status Loading, so only this task uses its memory.
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(shared.memory.ptr.add(slot as usize * EXPERT_BYTES), EXPERT_BYTES)
            };
            let result = file.read_exact_at(bytes, shared.experts + (key * EXPERT_BYTES) as u64);
            let mut cache = shared.cache.lock().unwrap();
            cache.slots[slot as usize].status = if result.is_ok() { Status::Ready } else { Status::Failed };
            cache.forget_failed(slot);
            cache.stats.bytes_read += EXPERT_BYTES as u64;
            shared.changed.notify_all();
        }));
    }

    /// Starts to read the wanted experts that are not in the cache, and keeps all of them until `finish`.
    pub fn begin(&self, layer: usize, wanted: &[u8]) -> Wanted {
        let shared = &*self.shared;
        let mut cache = shared.cache.lock().unwrap();
        let mut pinned: Vec<(u8, u32)> = Vec::with_capacity(wanted.len());
        let mut missing = vec![];
        for e in wanted {
            match cache.slot_of[layer * EXPERTS + *e as usize] {
                Some(slot) => {
                    cache.pin(slot);
                    pinned.push((*e, slot));
                }
                None => missing.push(*e),
            }
        }
        cache.stats.hits += pinned.len() as u64;
        cache.stats.misses += missing.len() as u64;
        if let Some((_, slots)) = cache.prefetched.take_if(|(l, _)| *l == layer) {
            slots.into_iter().for_each(|s| cache.unpin(s));
        }
        for e in missing {
            let key = layer * EXPERTS + e as usize;
            let slot = loop {
                match cache.claim(key) {
                    Some(slot) => break slot,
                    None => cache = shared.changed.wait(cache).unwrap(),
                }
            };
            self.load(key, slot);
            pinned.push((e, slot));
        }
        Wanted { layer, pinned }
    }

    /// Calls `ready` with the wanted experts: first the experts in the cache, then the others when they arrive.
    pub fn finish(&self, wanted: Wanted, ready: &mut dyn FnMut(&[(u8, &[u8])])) -> io::Result<()> {
        let shared = &*self.shared;
        let Wanted { layer, mut pinned } = wanted;
        let mut cache = shared.cache.lock().unwrap();
        let mut result = Ok(());
        while !pinned.is_empty() {
            let status = |slot: u32| cache.slots[slot as usize].status;
            let (arrived, rest): (Vec<_>, _) = pinned.iter().partition(|(_, s)| status(*s) != Status::Loading);
            if arrived.is_empty() {
                cache = shared.changed.wait(cache).unwrap();
                continue;
            }
            pinned = rest;
            if let Some((e, _)) = arrived.iter().find(|(_, s)| status(*s) == Status::Failed) {
                result = Err(Error::other(format!("cannot read expert {e} of layer {layer} from the model file")));
            } else if result.is_ok() {
                drop(cache);
                let bytes = |slot: u32| {
                    // SAFETY: the slot is pinned and ready, so no thread writes to its memory.
                    unsafe {
                        std::slice::from_raw_parts(shared.memory.ptr.add(slot as usize * EXPERT_BYTES), EXPERT_BYTES)
                    }
                };
                ready(&arrived.iter().map(|(e, slot)| (*e, bytes(*slot))).collect::<Vec<_>>());
                cache = shared.cache.lock().unwrap();
            }
            arrived.iter().for_each(|(_, slot)| cache.unpin(*slot));
        }
        result
    }

    /// Starts to read the experts that the layer will probably use.
    pub fn prefetch(&self, layer: usize, experts: impl Iterator<Item = usize>) {
        let mut cache = self.shared.cache.lock().unwrap();
        if let Some((_, slots)) = cache.prefetched.take() {
            slots.into_iter().for_each(|s| cache.unpin(s));
        }
        let mut slots = vec![];
        for key in experts.map(|e| layer * EXPERTS + e) {
            if let Some(slot) = cache.slot_of[key] {
                cache.pin(slot);
                slots.push(slot);
            } else if let Some(slot) = cache.claim(key) {
                self.load(key, slot);
                slots.push(slot);
            }
        }
        cache.prefetched = Some((layer, slots));
    }

    pub fn stats(&self) -> StoreStats {
        let cache = self.shared.cache.lock().unwrap();
        StoreStats { cached: cache.slots.iter().filter(|s| s.status == Status::Ready).count(), ..cache.stats }
    }

    pub fn engram_rows(&self, rows: &[u64], out: &mut [f32]) -> io::Result<()> {
        let engram = self.engram;
        let per_block = (BLOCK / ENGRAM_BYTES) as u64;
        self.read_rows(
            rows,
            ENGRAM_WIDTH,
            out,
            move |row| {
                (engram + (row % per_block) * ENGRAM_BYTES as u64 + row / per_block * BLOCK as u64, ENGRAM_BYTES)
            },
            |bytes, out| {
                for (bytes, out) in bytes.chunks(NIBBLES_BYTES).zip(out.chunks_mut(Q4_COLS)) {
                    unpack_nibbles(bytes, &CURVED, out);
                }
            },
        )
    }

    pub fn embeddings(&self, tokens: &[u32], out: &mut [f32]) -> io::Result<()> {
        let embedding = self.embedding;
        self.read_rows(
            tokens,
            HIDDEN,
            out,
            move |t| (embedding + t as u64 * EMBEDDING_BYTES as u64, EMBEDDING_BYTES),
            |bytes, out| {
                let (codes, scales) = bytes.split_at(HIDDEN);
                for ((codes, scale), out) in
                    codes.chunks(Q8_BLOCK).zip(scales.as_chunks().0).zip(out.chunks_mut(Q8_BLOCK))
                {
                    for (c, o) in codes.iter().zip(out) {
                        *o = *c as i8 as f32 * f32::from_le_bytes(*scale);
                    }
                }
            },
        )
    }

    /// Divides the rows between the reader threads. `place` gives the offset and the length of a row.
    fn read_rows<T: Copy + Send + 'static>(
        &self,
        rows: &[T],
        width: usize,
        out: &mut [f32],
        place: impl Fn(T) -> (u64, usize) + Copy + Send + 'static,
        decode: fn(&[u8], &mut [f32]),
    ) -> io::Result<()> {
        assert_eq!(out.len(), rows.len() * width);
        let each = rows.len().div_ceil(self.readers.len()).max(1);
        let (done, results) = channel();
        for (i, rows) in rows.chunks(each).enumerate() {
            let (rows, done) = (rows.to_vec(), done.clone());
            self.send(Box::new(move |file| {
                let mut buffer = Blocks::new(2 * BLOCK);
                let mut values = vec![0.0; rows.len() * width];
                let result: io::Result<()> = rows.iter().zip(values.chunks_mut(width)).try_for_each(|(row, out)| {
                    let (offset, len) = place(*row);
                    let start = (offset % BLOCK as u64) as usize;
                    let bytes = &mut buffer.bytes()[..(start + len).next_multiple_of(BLOCK)];
                    file.read_exact_at(bytes, offset - start as u64)?;
                    decode(&bytes[start..start + len], out);
                    Ok(())
                });
                let _ = done.send((i, result.map(|()| values)));
            }));
        }
        drop(done);
        for (i, values) in results {
            let values = values?;
            out[i * each * width..][..values.len()].copy_from_slice(&values);
        }
        Ok(())
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        self.tasks = None;
        for r in self.readers.drain(..) {
            let _ = r.join();
        }
    }
}

fn read_tasks(file: &File, queue: &Mutex<Receiver<Task>>) {
    loop {
        let task = queue.lock().unwrap().recv();
        match task {
            Ok(task) => task(file),
            Err(_) => return,
        }
    }
}

/// Reads 32 values from `NIBBLES_BYTES` bytes.
pub fn unpack_nibbles(bytes: &[u8], levels: &[i8; 16], out: &mut [f32]) {
    let scale = f16_to_f32([bytes[0], bytes[1]]);
    for (i, byte) in bytes[2..].iter().enumerate() {
        out[i] = levels[(byte & 15) as usize] as f32 * scale;
        out[16 + i] = levels[(byte >> 4) as usize] as f32 * scale;
    }
}
