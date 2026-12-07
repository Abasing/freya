#[cfg(target_os = "windows")]
use std::time::Instant;
use std::{
    ffi::{
        CStr,
        CString,
    },
    num::NonZeroU32,
};

use freya_engine::prelude::{
    ColorType,
    DirectContext,
    Format,
    FramebufferInfo,
    Interface,
    Surface as SkiaSurface,
    SurfaceOrigin,
    backend_render_targets,
    direct_contexts,
    gpu::ContextOptions,
};
use gl::{
    types::*,
    *,
};
#[cfg(target_os = "windows")]
use glutin::display::Display;
use glutin::{
    config::{
        Config,
        ConfigTemplateBuilder,
        GlConfig,
    },
    context::{
        ContextApi,
        ContextAttributesBuilder,
        GlProfile,
        NotCurrentGlContext,
        PossiblyCurrentContext,
        Version,
    },
    display::{
        GetGlDisplay,
        GlDisplay,
    },
    prelude::{
        GlSurface,
        PossiblyCurrentGlContext,
    },
    surface::{
        Surface as GlutinSurface,
        SurfaceAttributesBuilder,
        SwapInterval,
        WindowSurface,
    },
};
use glutin_winit::{
    ApiPreference,
    DisplayBuilder,
};
use raw_window_handle::HasWindowHandle;
use winit::{
    dpi::PhysicalSize,
    event_loop::ActiveEventLoop,
    window::{
        Window,
        WindowAttributes,
    },
};

#[cfg(target_os = "windows")]
use crate::drivers::gl_readback::ReadbackPresenter;
use crate::drivers::surface::wrap_render_target;

/// Graphics driver using OpenGL.
pub struct OpenGLDriver {
    pub(crate) gr_context: DirectContext,
    pub(crate) gl_surface: GlutinSurface<WindowSurface>,
    pub(crate) gl_context: PossiblyCurrentContext,
    pub(crate) fb_info: FramebufferInfo,
    pub(crate) num_samples: usize,
    pub(crate) stencil_size: usize,
    pub(crate) surface: SkiaSurface,
    pub(crate) gpu_name: Option<String>,
    #[cfg(target_os = "windows")]
    last_present: Option<Instant>,
    #[cfg(target_os = "windows")]
    framebuffer_checked: bool,
    #[cfg(target_os = "windows")]
    readback: Option<ReadbackPresenter>,
}

impl Drop for OpenGLDriver {
    fn drop(&mut self) {
        if !self.gl_context.is_current() && self.gl_context.make_current(&self.gl_surface).is_err()
        {
            #[cfg(target_os = "windows")]
            if let Some(readback) = &mut self.readback {
                readback.abandon();
            }
            self.gr_context.abandon();
            return;
        }

        #[cfg(target_os = "windows")]
        drop(self.readback.take());
        self.gr_context.release_resources_and_abandon();
    }
}

impl OpenGLDriver {
    pub fn resource_cache_usage(&self) -> (usize, usize) {
        let usage = self.gr_context.resource_cache_usage();
        (usage.resource_bytes, self.gr_context.resource_cache_limit())
    }

    pub fn new(
        event_loop: &ActiveEventLoop,
        window_attributes: WindowAttributes,
        gpu_resource_cache_limit: usize,
    ) -> Result<(Self, Window), Box<dyn std::error::Error>> {
        let transparent = window_attributes.transparent;
        let template = Self::config_template(transparent);

        let build_with_preference =
            |preference| -> Result<(Self, Window), Box<dyn std::error::Error>> {
                let display_builder = DisplayBuilder::new()
                    .with_preference(preference)
                    .with_window_attributes(Some(window_attributes.clone()));
                let (window, gl_config) =
                    display_builder.build(event_loop, template.clone(), |configs| {
                        Self::pick_config(configs, transparent)
                    })?;
                let window = window.ok_or("OpenGL display builder returned no window")?;
                let driver = Self::build(&gl_config, &window, gpu_resource_cache_limit)?;

                Ok((driver, window))
            };

        match build_with_preference(ApiPreference::FallbackEgl) {
            Ok(result) => Ok(result),
            Err(error) => {
                tracing::warn!("OpenGL initialization failed, retrying with EGL: {error}");
                build_with_preference(ApiPreference::PreferEgl)
            }
        }
    }

    /// Build the driver on an existing window instead of creating a new one.
    pub fn from_window(
        event_loop: &ActiveEventLoop,
        window: &Window,
        gpu_resource_cache_limit: usize,
        transparent: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let template = Self::config_template(transparent)
            .compatible_with_native_window(window.window_handle()?.as_raw());

        let build_with_preference = |preference| -> Result<Self, Box<dyn std::error::Error>> {
            let display_builder = DisplayBuilder::new().with_preference(preference);
            let (_, gl_config) =
                display_builder.build(event_loop, template.clone(), |configs| {
                    Self::pick_config(configs, transparent)
                })?;

            Self::build(&gl_config, window, gpu_resource_cache_limit)
        };

        match build_with_preference(ApiPreference::FallbackEgl) {
            Ok(driver) => Ok(driver),
            Err(error) => {
                tracing::warn!("OpenGL recovery failed, retrying with EGL: {error}");
                build_with_preference(ApiPreference::PreferEgl)
            }
        }
    }

    fn build(
        gl_config: &Config,
        window: &Window,
        gpu_resource_cache_limit: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let window_handle = window.window_handle()?.as_raw();

        let context_attributes = [
            ContextAttributesBuilder::new()
                .with_profile(GlProfile::Core)
                .with_context_api(ContextApi::OpenGl(Some(Version::new(4, 6))))
                .build(Some(window_handle)),
            ContextAttributesBuilder::new()
                .with_profile(GlProfile::Core)
                .build(Some(window_handle)),
            ContextAttributesBuilder::new()
                .with_profile(GlProfile::Compatibility)
                .build(Some(window_handle)),
            ContextAttributesBuilder::new()
                .with_context_api(ContextApi::Gles(None))
                .build(Some(window_handle)),
        ];

        let not_current_gl_context = context_attributes
            .iter()
            .find_map(|attributes| {
                unsafe { gl_config.display().create_context(gl_config, attributes) }
                    .inspect_err(|error| {
                        tracing::warn!("Failed to create an OpenGL context: {error}")
                    })
                    .ok()
            })
            .ok_or("could not create an OpenGL context with any profile")?;

        let size = window.inner_size();

        let attrs = SurfaceAttributesBuilder::<WindowSurface>::new().build(
            window_handle,
            NonZeroU32::new(size.width).ok_or("OpenGL window has zero width")?,
            NonZeroU32::new(size.height).ok_or("OpenGL window has zero height")?,
        );

        let gl_surface = unsafe {
            gl_config
                .display()
                .create_window_surface(gl_config, &attrs)?
        };

        let gl_context = not_current_gl_context.make_current(&gl_surface)?;

        if let Err(error) =
            gl_surface.set_swap_interval(&gl_context, SwapInterval::Wait(NonZeroU32::MIN))
        {
            tracing::warn!("Failed to enable OpenGL vsync: {error}");
        }

        load_with(|s| {
            gl_config
                .display()
                .get_proc_address(CString::new(s).unwrap().as_c_str())
        });
        let interface = Interface::new_load_with(|name| {
            if name == "eglGetCurrentDisplay" {
                return std::ptr::null();
            }
            gl_config
                .display()
                .get_proc_address(CString::new(name).unwrap().as_c_str())
        })
        .ok_or("could not create OpenGL interface")?;

        let fb_info = {
            let mut fboid: GLint = 0;
            unsafe { GetIntegerv(FRAMEBUFFER_BINDING, &mut fboid) };

            FramebufferInfo {
                fboid: fboid.try_into()?,
                format: Format::RGBA8.into(),
                ..Default::default()
            }
        };

        let renderer = unsafe { GetString(RENDERER) };
        let gpu_name = (!renderer.is_null()).then(|| {
            unsafe { CStr::from_ptr(renderer.cast()) }
                .to_string_lossy()
                .into_owned()
        });

        let num_samples = gl_config.num_samples() as usize;
        let stencil_size = gl_config.stencil_size() as usize;

        #[allow(unused_mut)]
        let mut context_options = ContextOptions::default();
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        if let Some(dir) = crate::drivers::gl_program_cache::apply(&mut context_options) {
            let version = unsafe { GetString(VERSION) };
            let version = (!version.is_null())
                .then(|| unsafe { CStr::from_ptr(version.cast()) }.to_string_lossy());
            let mut binary_formats: GLint = 0;
            unsafe { GetIntegerv(NUM_PROGRAM_BINARY_FORMATS, &mut binary_formats) };
            tracing::info!(
                dir = %dir.display(),
                ?version,
                binary_formats,
                "OpenGL program cache"
            );
        }

        let mut gr_context = direct_contexts::make_gl(interface, Some(&context_options))
            .ok_or("could not create OpenGL direct context")?;

        gr_context.set_resource_cache_limit(gpu_resource_cache_limit);

        let render_target = backend_render_targets::make_gl(
            (size.width as i32, size.height as i32),
            num_samples,
            stencil_size,
            fb_info,
        );
        let surface = wrap_render_target(
            &mut gr_context,
            &render_target,
            SurfaceOrigin::BottomLeft,
            ColorType::RGBA8888,
        )
        .ok_or("could not create OpenGL skia surface")?;

        let driver = OpenGLDriver {
            gl_context,
            gl_surface,
            gr_context,
            num_samples,
            stencil_size,
            fb_info,
            surface,
            gpu_name,
            #[cfg(target_os = "windows")]
            last_present: None,
            #[cfg(target_os = "windows")]
            framebuffer_checked: !matches!(gl_config.display(), Display::Wgl(_)),
            #[cfg(target_os = "windows")]
            readback: None,
        };

        Ok(driver)
    }

    pub fn present(&mut self, window: &Window, render: impl FnOnce(&mut SkiaSurface)) {
        if !self.gl_context.is_current() {
            self.gl_context.make_current(&self.gl_surface).unwrap();
        }

        #[cfg(target_os = "windows")]
        if !self.framebuffer_checked && window.is_visible() != Some(false) {
            self.framebuffer_checked = true;
            if ReadbackPresenter::is_supported() && !self.default_framebuffer_takes_draws() {
                self.start_readback(window);
            }
        }

        let cache_before = self.gr_context.resource_cache_usage();
        let record_started = std::time::Instant::now();
        render(&mut self.surface);
        let flush_started = std::time::Instant::now();

        window.pre_present_notify();
        self.gr_context.flush_submit_and_sync_cpu();
        let present_started = std::time::Instant::now();
        #[cfg(target_os = "windows")]
        if let Some(readback) = &mut self.readback {
            readback.present();
            self.gr_context.reset(None);
        } else {
            self.swap_buffers();
        }
        #[cfg(not(target_os = "windows"))]
        self.swap_buffers();
        let wait_started = std::time::Instant::now();

        #[cfg(target_os = "windows")]
        crate::drivers::wait_for_display(window, &mut self.last_present);

        let cache_after = self.gr_context.resource_cache_usage();
        #[cfg(target_os = "windows")]
        let readback = self.readback.is_some();
        #[cfg(not(target_os = "windows"))]
        let readback = false;
        crate::frame_timing::end_frame(crate::frame_timing::DriverStages {
            record: flush_started - record_started,
            flush: present_started - flush_started,
            present: wait_started - present_started,
            wait: wait_started.elapsed(),
            readback,
            cache_bytes_before: cache_before.resource_bytes,
            cache_bytes_after: cache_after.resource_bytes,
            cache_count_before: cache_before.resource_count,
            cache_count_after: cache_after.resource_count,
        });
    }

    fn swap_buffers(&self) {
        if let Err(error) = self.gl_surface.swap_buffers(&self.gl_context) {
            tracing::error!("Failed to swap buffers: {:?}", error);
        }
    }

    #[cfg(target_os = "windows")]
    fn default_framebuffer_takes_draws(&mut self) -> bool {
        const EXPECTED: [u8; 4] = [64, 128, 191, 255];
        let (x, y) = (self.surface.width() / 2, self.surface.height() / 2);
        let mut pixel = [0u8; 4];
        let error = unsafe {
            while GetError() != NO_ERROR {}
            BindFramebuffer(FRAMEBUFFER, self.fb_info.fboid);
            BindBuffer(PIXEL_PACK_BUFFER, 0);
            Disable(SCISSOR_TEST);
            Disable(DITHER);
            ColorMask(TRUE, TRUE, TRUE, TRUE);
            ClearColor(0.25, 0.5, 0.75, 1.0);
            Clear(COLOR_BUFFER_BIT);
            ReadPixels(x, y, 1, 1, RGBA, UNSIGNED_BYTE, pixel.as_mut_ptr().cast());
            GetError()
        };
        self.gr_context.reset(None);

        error != NO_ERROR
            || pixel
                .iter()
                .zip(EXPECTED)
                .all(|(channel, expected)| channel.abs_diff(expected) <= 4)
    }

    #[cfg(target_os = "windows")]
    fn start_readback(&mut self, window: &Window) {
        let size = window.inner_size();
        let readback = ReadbackPresenter::new(window, size);
        self.gr_context.reset(None);
        let readback = match readback {
            Ok(readback) => readback,
            Err(error) => {
                tracing::error!("Failed to set up OpenGL readback presenting: {error}");
                return;
            }
        };

        let fb_info = self.fb_info;
        self.fb_info.fboid = readback.framebuffer();
        self.readback = Some(readback);
        match self.wrap_surface(size) {
            Some(surface) => {
                self.surface = surface;
                tracing::warn!(
                    "OpenGL window framebuffer drops every draw, presenting through readback"
                );
            }
            None => {
                tracing::error!("Failed to wrap the OpenGL readback framebuffer");
                self.readback = None;
                self.fb_info = fb_info;
                self.gr_context.reset(None);
            }
        }
    }

    fn wrap_surface(&mut self, size: PhysicalSize<u32>) -> Option<SkiaSurface> {
        #[cfg(target_os = "windows")]
        let (num_samples, origin) = match self.readback {
            Some(_) => (0, SurfaceOrigin::TopLeft),
            None => (self.num_samples, SurfaceOrigin::BottomLeft),
        };
        #[cfg(not(target_os = "windows"))]
        let (num_samples, origin) = (self.num_samples, SurfaceOrigin::BottomLeft);

        let render_target = backend_render_targets::make_gl(
            (size.width as i32, size.height as i32),
            num_samples,
            self.stencil_size,
            self.fb_info,
        );
        wrap_render_target(
            &mut self.gr_context,
            &render_target,
            origin,
            ColorType::RGBA8888,
        )
    }

    pub fn resize(&mut self, size: PhysicalSize<u32>) {
        #[cfg(target_os = "windows")]
        if let Some(readback) = &mut self.readback {
            if !self.gl_context.is_current() {
                let _ = self.gl_context.make_current(&self.gl_surface);
            }
            if let Err(error) = readback.resize(size) {
                tracing::error!("Failed to resize the readback framebuffer: {error}");
            }
            self.gr_context.reset(None);
        }

        let surface = self
            .wrap_surface(size)
            .expect("Could not create skia surface");

        self.gl_surface.resize(
            &self.gl_context,
            NonZeroU32::new(size.width.max(1)).unwrap(),
            NonZeroU32::new(size.height.max(1)).unwrap(),
        );

        self.surface = surface;
    }

    fn config_template(transparent: bool) -> ConfigTemplateBuilder {
        ConfigTemplateBuilder::new()
            // Always with alpha on Android, without it, Skia cannot read the window's
            // framebuffer back there, and a backdrop blur silently draws nothing.
            .with_alpha_size(if transparent || cfg!(target_os = "android") {
                8
            } else {
                0
            })
            .with_transparency(transparent)
    }

    /// Pick the OpenGL config.
    fn pick_config(configs: Box<dyn Iterator<Item = Config> + '_>, transparent: bool) -> Config {
        configs
            .max_by_key(|config| {
                let supports_transparency =
                    transparent && config.supports_transparency().unwrap_or(false);

                (
                    config.hardware_accelerated(),
                    supports_transparency,
                    -(config.num_samples() as i32),
                )
            })
            .expect("at least one OpenGL config")
    }
}
