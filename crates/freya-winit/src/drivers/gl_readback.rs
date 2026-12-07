use std::{
    num::NonZeroU32,
    ptr,
    time::{
        Duration,
        Instant,
    },
};

use gl::{
    types::*,
    *,
};
use raw_window_handle::{
    HasDisplayHandle,
    HasWindowHandle,
};
use winit::{
    dpi::PhysicalSize,
    window::Window,
};

use crate::drivers::software::{
    DisplayHandleWrapper,
    WindowHandleWrapper,
};

/// Presents OpenGL frames rendered into an offscreen framebuffer by reading them back and
/// blitting them to the window through GDI, for windows whose default framebuffer drops
/// every draw.
///
/// Readback is synchronous: frames are only drawn on demand, so presenting a frame late
/// would leave the previous one on screen until the next redraw.
pub(crate) struct ReadbackPresenter {
    _context: softbuffer::Context<DisplayHandleWrapper>,
    surface: softbuffer::Surface<DisplayHandleWrapper, WindowHandleWrapper>,
    framebuffer: GLuint,
    color: GLuint,
    depth_stencil: GLuint,
    pack_buffer: GLuint,
    size: PhysicalSize<u32>,
    timings: FrameTimings,
}

impl ReadbackPresenter {
    pub(crate) fn new(window: &Window, size: PhysicalSize<u32>) -> Result<Self, String> {
        let display_handle = window
            .display_handle()
            .map_err(|err| err.to_string())?
            .as_raw();
        let window_handle = window
            .window_handle()
            .map_err(|err| err.to_string())?
            .as_raw();
        let context = softbuffer::Context::new(DisplayHandleWrapper(display_handle))
            .map_err(|err| format!("could not create softbuffer context: {err}"))?;
        let surface = softbuffer::Surface::new(&context, WindowHandleWrapper(window_handle))
            .map_err(|err| format!("could not create softbuffer surface: {err}"))?;

        let mut presenter = Self {
            _context: context,
            surface,
            framebuffer: 0,
            color: 0,
            depth_stencil: 0,
            pack_buffer: 0,
            size,
            timings: FrameTimings::default(),
        };
        unsafe {
            GenFramebuffers(1, &mut presenter.framebuffer);
            GenRenderbuffers(1, &mut presenter.color);
            GenRenderbuffers(1, &mut presenter.depth_stencil);
            GenBuffers(1, &mut presenter.pack_buffer);
        }
        presenter.resize(size)?;
        Ok(presenter)
    }

    pub(crate) fn framebuffer(&self) -> GLuint {
        self.framebuffer
    }

    pub(crate) fn resize(&mut self, size: PhysicalSize<u32>) -> Result<(), String> {
        let (Some(width), Some(height)) =
            (NonZeroU32::new(size.width), NonZeroU32::new(size.height))
        else {
            return Ok(());
        };
        self.size = size;
        self.surface
            .resize(width, height)
            .map_err(|err| format!("could not size softbuffer surface: {err}"))?;

        let (width, height) = (width.get() as GLsizei, height.get() as GLsizei);
        let status = unsafe {
            BindRenderbuffer(RENDERBUFFER, self.color);
            RenderbufferStorage(RENDERBUFFER, RGBA8, width, height);
            BindRenderbuffer(RENDERBUFFER, self.depth_stencil);
            RenderbufferStorage(RENDERBUFFER, DEPTH24_STENCIL8, width, height);
            BindRenderbuffer(RENDERBUFFER, 0);

            BindFramebuffer(FRAMEBUFFER, self.framebuffer);
            FramebufferRenderbuffer(FRAMEBUFFER, COLOR_ATTACHMENT0, RENDERBUFFER, self.color);
            FramebufferRenderbuffer(
                FRAMEBUFFER,
                DEPTH_STENCIL_ATTACHMENT,
                RENDERBUFFER,
                self.depth_stencil,
            );
            let status = CheckFramebufferStatus(FRAMEBUFFER);

            BindBuffer(PIXEL_PACK_BUFFER, self.pack_buffer);
            BufferData(
                PIXEL_PACK_BUFFER,
                width as GLsizeiptr * height as GLsizeiptr * 4,
                ptr::null(),
                STREAM_READ,
            );
            BindBuffer(PIXEL_PACK_BUFFER, 0);
            status
        };
        if status != FRAMEBUFFER_COMPLETE {
            return Err(format!(
                "offscreen framebuffer incomplete at {width}x{height}: {status:#06x}"
            ));
        }
        Ok(())
    }

    /// Read the rendered frame back and blit it to the window. Leaves the GL state Skia
    /// tracks changed, so its context must be reset afterwards.
    pub(crate) fn present(&mut self, render: Duration) {
        let started = Instant::now();
        let (width, height) = (self.size.width as usize, self.size.height as usize);
        let mut buffer = match self.surface.buffer_mut() {
            Ok(buffer) => buffer,
            Err(err) => {
                tracing::error!("Failed to acquire the readback buffer: {err:?}");
                return;
            }
        };
        if buffer.len() != width * height {
            tracing::error!(
                buffer = buffer.len(),
                width,
                height,
                "Readback buffer does not match the framebuffer size"
            );
            return;
        }

        let mapped = unsafe {
            BindFramebuffer(READ_FRAMEBUFFER, self.framebuffer);
            PixelStorei(PACK_ALIGNMENT, 4);
            PixelStorei(PACK_ROW_LENGTH, 0);
            PixelStorei(PACK_SKIP_ROWS, 0);
            PixelStorei(PACK_SKIP_PIXELS, 0);
            BindBuffer(PIXEL_PACK_BUFFER, self.pack_buffer);
            ReadPixels(
                0,
                0,
                width as GLsizei,
                height as GLsizei,
                BGRA,
                UNSIGNED_INT_8_8_8_8_REV,
                ptr::null_mut(),
            );
            let mapped = MapBufferRange(
                PIXEL_PACK_BUFFER,
                0,
                (buffer.len() * 4) as GLsizeiptr,
                MAP_READ_BIT,
            );
            if !mapped.is_null() {
                ptr::copy_nonoverlapping(mapped.cast::<u32>(), buffer.as_mut_ptr(), buffer.len());
                UnmapBuffer(PIXEL_PACK_BUFFER);
            }
            BindBuffer(PIXEL_PACK_BUFFER, 0);
            if mapped.is_null() {
                ReadPixels(
                    0,
                    0,
                    width as GLsizei,
                    height as GLsizei,
                    BGRA,
                    UNSIGNED_INT_8_8_8_8_REV,
                    buffer.as_mut_ptr().cast(),
                );
            }
            !mapped.is_null()
        };
        let read_back = Instant::now();

        if let Err(err) = buffer.present() {
            tracing::error!("Failed to present the readback buffer: {err:?}");
        }

        self.timings.record(
            render,
            read_back - started,
            read_back.elapsed(),
            mapped,
            self.size,
        );
    }
}

impl Drop for ReadbackPresenter {
    fn drop(&mut self) {
        unsafe {
            DeleteBuffers(1, &self.pack_buffer);
            DeleteFramebuffers(1, &self.framebuffer);
            DeleteRenderbuffers(1, &self.depth_stencil);
            DeleteRenderbuffers(1, &self.color);
        }
    }
}

#[derive(Default)]
struct FrameTimings {
    frames: u64,
    window_frames: u32,
    render: Duration,
    readback: Duration,
    blit: Duration,
    slowest: Duration,
    unmapped: u32,
}

impl FrameTimings {
    fn record(
        &mut self,
        render: Duration,
        readback: Duration,
        blit: Duration,
        mapped: bool,
        size: PhysicalSize<u32>,
    ) {
        self.frames += 1;
        self.window_frames += 1;
        self.render += render;
        self.readback += readback;
        self.blit += blit;
        self.slowest = self.slowest.max(render + readback + blit);
        self.unmapped += u32::from(!mapped);

        if !matches!(self.frames, 1 | 10 | 120) && !self.frames.is_multiple_of(600) {
            return;
        }
        let average = |total: Duration| {
            format!(
                "{:.2}",
                total.as_secs_f64() * 1000.0 / f64::from(self.window_frames)
            )
        };
        tracing::info!(
            frames = self.frames,
            window_frames = self.window_frames,
            width = size.width,
            height = size.height,
            render_ms = average(self.render),
            readback_ms = average(self.readback),
            blit_ms = average(self.blit),
            slowest_ms = format!("{:.2}", self.slowest.as_secs_f64() * 1000.0),
            unmapped = self.unmapped,
            "OpenGL readback present timing"
        );
        *self = Self {
            frames: self.frames,
            ..Self::default()
        };
    }
}
