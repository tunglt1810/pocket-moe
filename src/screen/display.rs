//! The outer screen through the mode-setting interface of the kernel, without Android.

use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::{self, Error};
use std::os::fd::AsRawFd;

unsafe extern "C" {
    fn ioctl(fd: i32, request: i32, ...) -> i32;
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
}

#[repr(C)]
#[derive(Default)]
struct Resources {
    fbs: u64,
    crtcs: u64,
    connectors: u64,
    encoders: u64,
    fb_count: u32,
    crtc_count: u32,
    connector_count: u32,
    encoder_count: u32,
    limits: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Mode {
    clock: u32,
    width: u16,
    horizontal: [u16; 4],
    height: u16,
    vertical: [u16; 4],
    refresh: u32,
    flags: u32,
    kind: u32,
    name: [u8; 32],
}

#[repr(C)]
#[derive(Default)]
struct Connector {
    encoders: u64,
    modes: u64,
    properties: u64,
    values: u64,
    mode_count: u32,
    property_count: u32,
    encoder_count: u32,
    encoder: u32,
    id: u32,
    kind: u32,
    kind_id: u32,
    rest: [u32; 5],
}

#[repr(C)]
#[derive(Default)]
struct Encoder {
    id: u32,
    kind: u32,
    crtc: u32,
    possible_crtcs: u32,
    possible_clones: u32,
}

#[repr(C)]
#[derive(Default)]
struct Crtc {
    connectors: u64,
    connector_count: u32,
    id: u32,
    fb: u32,
    x: u32,
    y: u32,
    gamma: u32,
    mode_valid: u32,
    mode: Mode,
}

#[repr(C)]
#[derive(Default)]
struct Dumb {
    height: u32,
    width: u32,
    bits: u32,
    flags: u32,
    handle: u32,
    pitch: u32,
    size: u64,
}

#[repr(C)]
#[derive(Default)]
struct Map {
    handle: u32,
    pad: u32,
    offset: u64,
}

#[repr(C)]
#[derive(Default)]
struct Framebuffer {
    id: u32,
    width: u32,
    height: u32,
    pitch: u32,
    bits: u32,
    depth: u32,
    handle: u32,
}

/// A mode-setting request: `_IOWR('d', number, T)`.
fn request<T>(card: &File, number: u32, value: &mut T) -> io::Result<()> {
    let code = 3 << 30 | (size_of::<T>() as u32) << 16 | 0x64 << 8 | number;
    match unsafe { ioctl(card.as_raw_fd(), code as i32, value as *mut T) } {
        0 => Ok(()),
        _ => Err(Error::other(format!("display request {number:#x}: {}", Error::last_os_error()))),
    }
}

pub(super) struct Display {
    card: File,
    crtc: u32,
    connector: u32,
    mode: Mode,
    stride: usize,
    /// One buffer is on the screen while the program draws the other one.
    buffers: Vec<(u32, &'static mut [u32])>,
}

impl Display {
    /// The outer screen is the second DSI connector.
    pub(super) fn open() -> io::Result<Display> {
        const DSI: u32 = 16;
        let card = OpenOptions::new().read(true).write(true).open("/dev/dri/card0")?;
        let mut r = Resources::default();
        request(&card, 0xa0, &mut r)?;
        let mut crtcs = vec![0u32; r.crtc_count as usize];
        let mut connectors = vec![0u32; r.connector_count as usize];
        let mut r = Resources {
            crtcs: crtcs.as_mut_ptr() as u64,
            connectors: connectors.as_mut_ptr() as u64,
            crtc_count: r.crtc_count,
            connector_count: r.connector_count,
            ..Default::default()
        };
        request(&card, 0xa0, &mut r)?;
        for id in connectors {
            let mut c = Connector { id, ..Default::default() };
            request(&card, 0xa7, &mut c)?;
            if (c.kind, c.kind_id) != (DSI, 2) {
                continue;
            }
            let mut modes = vec![Mode::default(); c.mode_count as usize];
            let mut encoders = vec![0u32; c.encoder_count as usize];
            let mut c = Connector {
                id,
                modes: modes.as_mut_ptr() as u64,
                encoders: encoders.as_mut_ptr() as u64,
                mode_count: c.mode_count,
                encoder_count: c.encoder_count,
                ..Default::default()
            };
            request(&card, 0xa7, &mut c)?;
            let missing = || Error::other("the outer screen has no usable mode");
            let mode = *modes.iter().find(|m| m.refresh == 60).or(modes.first()).ok_or_else(missing)?;
            let mut encoder = Encoder { id: *encoders.first().ok_or_else(missing)?, ..Default::default() };
            request(&card, 0xa6, &mut encoder)?;
            let crtc = *crtcs.get(encoder.possible_crtcs.trailing_zeros() as usize).ok_or_else(missing)?;
            let mut display = Display { card, crtc, connector: id, mode, stride: 0, buffers: vec![] };
            for _ in 0..2 {
                display.add_buffer()?;
            }
            return Ok(display);
        }
        Err(Error::other("no outer screen"))
    }

    fn add_buffer(&mut self) -> io::Result<()> {
        let (width, height) = (self.mode.width as u32, self.mode.height as u32);
        let mut dumb = Dumb { width, height, bits: 32, ..Default::default() };
        request(&self.card, 0xb2, &mut dumb)?;
        let mut fb = Framebuffer {
            width,
            height,
            pitch: dumb.pitch,
            bits: 32,
            depth: 24,
            handle: dumb.handle,
            ..Default::default()
        };
        request(&self.card, 0xae, &mut fb)?;
        let mut map = Map { handle: dumb.handle, ..Default::default() };
        request(&self.card, 0xb3, &mut map)?;
        const READ_WRITE: i32 = 3;
        const SHARED: i32 = 1;
        let size = dumb.size as usize;
        let fd = self.card.as_raw_fd();
        let address = unsafe { mmap(std::ptr::null_mut(), size, READ_WRITE, SHARED, fd, map.offset as i64) };
        if address as isize == -1 {
            return Err(Error::last_os_error());
        }
        self.stride = dumb.pitch as usize / 4;
        self.buffers.push((fb.id, unsafe { std::slice::from_raw_parts_mut(address.cast(), size / 4) }));
        Ok(())
    }

    pub(super) fn show(&mut self, paint: impl FnOnce(&mut [u32], usize)) -> io::Result<()> {
        self.buffers.swap(0, 1);
        let (fb, pixels) = &mut self.buffers[0];
        pixels.fill(0);
        paint(pixels, self.stride);
        let mut crtc = Crtc {
            connectors: &raw const self.connector as u64,
            connector_count: 1,
            id: self.crtc,
            fb: *fb,
            mode_valid: 1,
            mode: self.mode,
            ..Default::default()
        };
        request(&self.card, 0xa2, &mut crtc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_have_the_sizes_of_the_kernel() {
        let sizes = [size_of::<Resources>(), size_of::<Connector>(), size_of::<Encoder>(), size_of::<Crtc>()];
        assert_eq!(sizes, [64, 80, 20, 104]);
        assert_eq!(
            [size_of::<Mode>(), size_of::<Dumb>(), size_of::<Map>(), size_of::<Framebuffer>()],
            [68, 32, 16, 28]
        );
    }
}
