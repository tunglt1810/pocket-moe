//! Compute threads that share the jobs of one parallel step.

use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

/// Idle threads spin before they sleep, because a token has hundreds of short parallel steps.
const SPINS: usize = 20_000;

type Job = *const (dyn Fn(usize) + Sync);

struct Shared {
    step: AtomicUsize,
    next: AtomicUsize,
    jobs: AtomicUsize,
    busy: AtomicUsize,
    stop: AtomicBool,
    job: Mutex<Option<SendJob>>,
}

#[derive(Clone, Copy)]
struct SendJob(Job);
// SAFETY: `run` keeps the closure alive until all threads finish the step.
unsafe impl Send for SendJob {}

pub struct Pool {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    running: Mutex<()>,
}

impl Pool {
    /// `threads` includes the thread that calls `new`. The same thread must call `run`.
    pub fn new(threads: usize) -> Pool {
        let cores = fast_cores();
        pin_to(cores);
        let shared = Arc::new(Shared {
            step: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
            jobs: AtomicUsize::new(0),
            busy: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            job: Mutex::new(None),
        });
        let threads = (1..threads)
            .map(|_| {
                let shared = shared.clone();
                thread::spawn(move || {
                    pin_to(cores);
                    worker(&shared)
                })
            })
            .collect();
        Pool { shared, threads, running: Mutex::new(()) }
    }

    /// Calls `job` one time for each index below `jobs`, and returns after the last call.
    pub fn run(&self, jobs: usize, job: &(dyn Fn(usize) + Sync)) {
        if jobs == 1 {
            return job(0);
        }
        let _one_step = self.running.lock().unwrap();
        let s = &self.shared;
        // SAFETY: the wait at the end makes sure that no thread uses `job` after this function returns.
        let job_ptr = unsafe { std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), Job>(job) };
        *s.job.lock().unwrap() = Some(SendJob(job_ptr));
        s.jobs.store(jobs, Relaxed);
        s.next.store(0, Relaxed);
        s.busy.store(self.threads.len(), Relaxed);
        s.step.fetch_add(1, Release);
        for t in &self.threads {
            t.thread().unpark();
        }
        take_jobs(s, job);
        while s.busy.load(Acquire) > 0 {
            std::hint::spin_loop();
        }
    }
}

impl Pool {
    /// Calls `job` with the index and the data of each chunk.
    pub fn chunks<T: Send>(&self, data: &mut [T], size: usize, job: &(dyn Fn(usize, &mut [T]) + Sync)) {
        let len = data.len();
        let parts = Parts::new(data);
        self.run(len.div_ceil(size), &|i| {
            // SAFETY: each index has its own chunk.
            job(i, unsafe { parts.get(i * size, size.min(len - i * size)) })
        });
    }
}

/// Lets jobs write to different parts of one slice.
pub struct Parts<'a, T> {
    ptr: *mut T,
    len: usize,
    slice: PhantomData<&'a mut [T]>,
}
// SAFETY: the caller of `get` makes sure that the parts are separate.
unsafe impl<T: Send> Sync for Parts<'_, T> {}

impl<'a, T> Parts<'a, T> {
    pub fn new(slice: &'a mut [T]) -> Parts<'a, T> {
        Parts { ptr: slice.as_mut_ptr(), len: slice.len(), slice: PhantomData }
    }

    /// # Safety
    /// No other part that is in use can have an item of this range.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn get(&self, start: usize, len: usize) -> &mut [T] {
        assert!(start <= self.len && len <= self.len - start);
        // SAFETY: the range is inside the slice, and the caller makes sure that it is exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), len) }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Release);
        for t in self.threads.drain(..) {
            t.thread().unpark();
            let _ = t.join();
        }
    }
}

/// Bit mask of all cores that are not in the group with the lowest clock. Zero if the system does not tell.
fn fast_cores() -> u64 {
    let clock = |core: usize| {
        let path = format!("/sys/devices/system/cpu/cpu{core}/cpufreq/cpuinfo_max_freq");
        std::fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
    };
    let clocks: Vec<u64> = (0..64).map_while(clock).collect();
    let lowest = clocks.iter().min();
    clocks.iter().enumerate().filter(|(_, c)| Some(*c) > lowest).fold(0, |mask, (core, _)| mask | 1 << core)
}

/// Keeps this thread on the fast cores, because Android moves threads to slow cores.
/// All threads get the same mask: Android pauses single fast cores, and then refuses a mask with only that core.
#[cfg(target_os = "linux")]
fn pin_to(mask: u64) {
    unsafe extern "C" {
        fn sched_setaffinity(thread: i32, size: usize, mask: *const u64) -> i32;
    }
    static WARNING: std::sync::Once = std::sync::Once::new();
    // SAFETY: the mask has the size that the call gets, and 0 is this thread.
    if mask != 0 && unsafe { sched_setaffinity(0, 8, &mask) } != 0 {
        WARNING.call_once(|| eprintln!("warning: the system does not let threads stay on the fast cores"));
    }
}

#[cfg(not(target_os = "linux"))]
fn pin_to(_: u64) {}

fn take_jobs(s: &Shared, job: &(dyn Fn(usize) + Sync)) {
    loop {
        let i = s.next.fetch_add(1, Relaxed);
        if i >= s.jobs.load(Relaxed) {
            return;
        }
        job(i);
    }
}

fn worker(s: &Shared) {
    let mut seen = 0;
    loop {
        let mut spins = 0;
        while s.step.load(Acquire) == seen {
            if s.stop.load(Acquire) {
                return;
            }
            spins += 1;
            if spins < SPINS { std::hint::spin_loop() } else { thread::park() }
        }
        seen += 1;
        let SendJob(job) = s.job.lock().unwrap().expect("a job exists for each step");
        // SAFETY: `run` waits for this thread before it returns.
        take_jobs(s, unsafe { &*job });
        s.busy.fetch_sub(1, Release);
    }
}
