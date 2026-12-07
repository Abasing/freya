use std::{
    num::NonZeroU32,
    ptr,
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

pub(crate) struct ReadbackPresenter {
    _context: softbuffer::Context<DisplayHandleWrapper>,
    surface: softbuffer::Surface<DisplayHandleWrapper, WindowHandleWrapper>,
    framebuffer: GLuint,
    color: GLuint,
    depth_stencil: GLuint,
    pack_buffer: GLuint,
    size: PhysicalSize<u32>,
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

    pub(crate) fn is_supported() -> bool {
        BindFramebuffer::is_loaded()
            && GenFramebuffers::is_loaded()
            && GenRenderbuffers::is_loaded()
            && FramebufferRenderbuffer::is_loaded()
            && GenBuffers::is_loaded()
            && MapBufferRange::is_loaded()
            && UnmapBuffer::is_loaded()
    }

    pub(crate) fn abandon(&mut self) {
        self.framebuffer = 0;
        self.color = 0;
        self.depth_stencil = 0;
        self.pack_buffer = 0;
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

    pub(crate) fn present(&mut self) {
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

        unsafe {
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
        }

        if let Err(err) = buffer.present() {
            tracing::error!("Failed to present the readback buffer: {err:?}");
        }
    }
}

impl Drop for ReadbackPresenter {
    fn drop(&mut self) {
        if self.framebuffer == 0 {
            return;
        }
        unsafe {
            DeleteBuffers(1, &self.pack_buffer);
            DeleteFramebuffers(1, &self.framebuffer);
            DeleteRenderbuffers(1, &self.depth_stencil);
            DeleteRenderbuffers(1, &self.color);
        }
    }
}
