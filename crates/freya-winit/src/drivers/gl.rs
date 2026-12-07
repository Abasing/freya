#[cfg(target_os = "windows")]
use std::time::Instant;
use std::{
    ffi::{
        CStr,
        CString,
        c_void,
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
};
use gl::{
    types::*,
    *,
};
use glutin::{
    config::{
        AsRawConfig,
        ColorBufferType,
        Config,
        ConfigTemplateBuilder,
        GlConfig,
    },
    context::{
        AsRawContext,
        ContextApi,
        ContextAttributesBuilder,
        GlProfile,
        NotCurrentGlContext,
        PossiblyCurrentContext,
        RawContext,
    },
    display::{
        Display,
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
use crate::drivers::{
    DriverError,
    probe::SAMPLED_FRAMES,
    surface::wrap_render_target,
};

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
    transparent: bool,
    frames: u64,
    #[cfg(target_os = "windows")]
    last_present: Option<Instant>,
    #[cfg(target_os = "windows")]
    pixel_format: Option<i32>,
    /// Replaces the glutin window surface when its default framebuffer drops every draw.
    #[cfg(target_os = "windows")]
    window_target: Option<wgl::WindowTarget>,
    /// Presents through GDI when no window framebuffer takes draws.
    #[cfg(target_os = "windows")]
    readback: Option<ReadbackPresenter>,
}

impl Drop for OpenGLDriver {
    fn drop(&mut self) {
        if !self.gl_context.is_current() && self.gl_context.make_current(&self.gl_surface).is_err()
        {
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
                let driver =
                    Self::build(&gl_config, &window, gpu_resource_cache_limit, transparent)?;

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

            Self::build(&gl_config, window, gpu_resource_cache_limit, transparent)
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
        transparent: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let window_handle = window.window_handle()?.as_raw();

        // glutin ignores SetPixelFormat failures, which leave the context without a usable
        // default framebuffer.
        #[cfg(target_os = "windows")]
        if let Config::Wgl(wgl_config) = gl_config
            && let Err(error) = unsafe { wgl_config.apply_on_native_window(&window_handle) }
        {
            tracing::warn!(
                pixel_format = ?gl_config.raw_config(),
                "Failed to set the WGL pixel format on the window: {error}"
            );
        }

        let context_attributes = [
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

        let (context_profile, not_current_gl_context) = ["core", "compatibility", "gles"]
            .into_iter()
            .zip(context_attributes.iter())
            .find_map(|(profile, attributes)| {
                unsafe { gl_config.display().create_context(gl_config, attributes) }
                    .inspect_err(|error| {
                        tracing::warn!("Failed to create an OpenGL context: {error}")
                    })
                    .ok()
                    .map(|context| (profile, context))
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

        let swap_interval =
            gl_surface.set_swap_interval(&gl_context, SwapInterval::Wait(NonZeroU32::MIN));
        if let Err(error) = &swap_interval {
            tracing::warn!("Failed to enable OpenGL vsync: {error}");
        }

        let display = gl_config.display();
        load_with(|name| proc_address(&display, name));
        let interface = Interface::new_load_with(|name| {
            if name == "eglGetCurrentDisplay" {
                return std::ptr::null();
            }
            proc_address(&display, name)
        })
        .ok_or("could not create OpenGL interface")?;
        #[cfg(target_os = "windows")]
        if let Display::Wgl(_) = display {
            wgl::log_core_entry_points();
        }

        let mut initial_viewport = [0 as GLint; 4];
        unsafe { GetIntegerv(VIEWPORT, initial_viewport.as_mut_ptr()) };

        let fb_info = {
            let mut fboid: GLint = 0;
            unsafe { GetIntegerv(FRAMEBUFFER_BINDING, &mut fboid) };

            FramebufferInfo {
                fboid: fboid.try_into()?,
                format: Format::RGBA8.into(),
                ..Default::default()
            }
        };

        let gl_string = |name: GLenum| {
            let value = unsafe { GetString(name) };
            (!value.is_null()).then(|| {
                unsafe { CStr::from_ptr(value.cast()) }
                    .to_string_lossy()
                    .into_owned()
            })
        };
        let gpu_name = gl_string(RENDERER);
        #[cfg(target_os = "windows")]
        let supports_composition = Some(wgl::CompositionQuery::new().supports(gl_config));
        #[cfg(not(target_os = "windows"))]
        let supports_composition: Option<bool> = None;

        tracing::info!(
            display = ?gl_config.display().version_string(),
            api = ?gl_config.api(),
            context_profile,
            color_buffer = ?gl_config.color_buffer_type(),
            alpha_size = gl_config.alpha_size(),
            depth_size = gl_config.depth_size(),
            stencil_size = gl_config.stencil_size(),
            num_samples = gl_config.num_samples(),
            srgb_capable = gl_config.srgb_capable(),
            float_pixels = gl_config.float_pixels(),
            hardware_accelerated = gl_config.hardware_accelerated(),
            supports_transparency = ?gl_config.supports_transparency(),
            supports_composition = ?supports_composition,
            single_buffered = gl_surface.is_single_buffered(),
            swap_interval_ok = swap_interval.is_ok(),
            fboid = fb_info.fboid,
            ?initial_viewport,
            pixel_format = ?gl_config.raw_config(),
            window_pixel_format = ?wgl_window_pixel_format(),
            vendor = ?gl_string(VENDOR),
            renderer = ?gpu_name,
            version = ?gl_string(VERSION),
            "OpenGL driver initialized"
        );

        let num_samples = gl_config.num_samples() as usize;
        let stencil_size = gl_config.stencil_size() as usize;

        let mut gr_context = direct_contexts::make_gl(interface, None)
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
            transparent,
            frames: 0,
            #[cfg(target_os = "windows")]
            last_present: None,
            #[cfg(target_os = "windows")]
            pixel_format: match gl_config.raw_config() {
                glutin::config::RawConfig::Wgl(index) => Some(index),
                #[allow(unreachable_patterns)]
                _ => None,
            },
            #[cfg(target_os = "windows")]
            window_target: None,
            #[cfg(target_os = "windows")]
            readback: None,
        };

        Ok(driver)
    }

    pub fn present(
        &mut self,
        window: &Window,
        render: impl FnOnce(&mut SkiaSurface),
    ) -> Result<(), DriverError> {
        self.make_current();

        let frame = self.frames + 1;
        let sampled = SAMPLED_FRAMES.contains(&frame);
        if sampled {
            log_gl_state(frame, "before render");
        }
        if frame == 1 && !self.raw_clear_test() {
            #[cfg(target_os = "windows")]
            {
                self.find_live_window_target(window);
                if self.window_target.is_none() {
                    self.probe_window_framebuffers(window);
                    self.start_readback(window);
                }
            }
        }

        #[cfg(target_os = "windows")]
        let render_started = Instant::now();
        render(&mut self.surface);
        self.frames = frame;
        let sample = super::probe::sample_frame("OpenGL", frame, &mut self.surface, window);

        window.pre_present_notify();
        self.gr_context.flush_submit_and_sync_cpu();
        #[cfg(target_os = "windows")]
        let rendered_center = (frame == 10).then(|| self.center_pixel());
        #[cfg(target_os = "windows")]
        if let Some(readback) = &mut self.readback {
            readback.present(render_started.elapsed());
            self.gr_context.reset(None);
        } else {
            self.swap_buffers();
        }
        #[cfg(not(target_os = "windows"))]
        self.swap_buffers();
        if sampled {
            log_gl_state(frame, "after swap");
        }
        #[cfg(target_os = "windows")]
        if let Some(rendered_center) = rendered_center {
            tracing::info!(
                frame,
                rendered_center = ?rendered_center,
                screen_center = ?wgl::screen_center_pixel(window),
                window_target = ?self.window_target.as_ref().map(|target| target.strategy),
                readback = self.readback.is_some(),
                "OpenGL presented pixel"
            );
        }

        #[cfg(target_os = "windows")]
        crate::drivers::wait_for_display(window, &mut self.last_present);

        // The background is cleared every frame, so an opaque window that reads back as
        // all zeros means the driver dropped every draw to the default framebuffer.
        if cfg!(target_os = "windows")
            && frame >= 10
            && !self.transparent
            && sample.is_some_and(|sample| sample.nothing_drawn)
        {
            tracing::error!(frame, "OpenGL frames are not reaching the window");
            return Err(DriverError::NothingDrawn);
        }

        Ok(())
    }

    fn make_current(&self) {
        #[cfg(target_os = "windows")]
        if let Some(target) = &self.window_target {
            if let RawContext::Wgl(context) = self.gl_context.raw_context()
                && !target.is_current(context)
                && let Err(error) = target.make_current(context)
            {
                tracing::error!("Failed to make the OpenGL context current: {error}");
            }
            return;
        }

        if !self.gl_context.is_current() {
            self.gl_context.make_current(&self.gl_surface).unwrap();
        }
    }

    fn swap_buffers(&self) {
        #[cfg(target_os = "windows")]
        if let Some(target) = &self.window_target {
            if let Err(error) = target.swap_buffers() {
                tracing::error!("Failed to swap buffers: {error}");
            }
            return;
        }

        if let Err(error) = self.gl_surface.swap_buffers(&self.gl_context) {
            tracing::error!("Failed to swap buffers: {:?}", error);
        }
    }

    #[cfg(target_os = "windows")]
    fn center_pixel(&mut self) -> [u8; 4] {
        let (x, y) = (self.surface.width() / 2, self.surface.height() / 2);
        let mut pixel = [0xA5u8; 4];
        unsafe {
            BindFramebuffer(READ_FRAMEBUFFER, self.fb_info.fboid);
            ReadPixels(x, y, 1, 1, RGBA, UNSIGNED_BYTE, pixel.as_mut_ptr().cast());
        }
        self.gr_context.reset(None);
        pixel
    }

    /// Try other ways of drawing to the window when the glutin window surface drops every draw,
    /// keeping the first one whose default framebuffer takes a clear.
    #[cfg(target_os = "windows")]
    fn find_live_window_target(&mut self, window: &Window) {
        let RawContext::Wgl(context) = self.gl_context.raw_context() else {
            return;
        };
        let Some(pixel_format) = self.pixel_format else {
            return;
        };
        let Ok(raw_window_handle::RawWindowHandle::Win32(handle)) =
            window.window_handle().map(|handle| handle.as_raw())
        else {
            return;
        };
        let hwnd = handle.hwnd.get() as wgl::HWND;
        let size = window.inner_size();
        let (x, y) = (self.surface.width() / 2, self.surface.height() / 2);

        let mut results = Vec::new();
        for strategy in wgl::Strategy::ALL {
            let target = match wgl::WindowTarget::new(strategy, hwnd, pixel_format, size) {
                Ok(target) => target,
                Err(error) => {
                    results.push(format!("{strategy:?}: {error}"));
                    continue;
                }
            };
            if let Err(error) = target.make_current(context) {
                results.push(format!("{strategy:?}: make current failed: {error}"));
                continue;
            }
            let result = unsafe { default_clear_and_read(x, y, 0) };
            results.push(format!("{strategy:?}: {}", pixel_result(result)));
            if is_expected(result) {
                self.window_target = Some(target);
                break;
            }
            let _ = self.gl_context.make_current(&self.gl_surface);
        }

        if self.window_target.is_none() {
            let _ = self.gl_context.make_current(&self.gl_surface);
        } else if let Err(error) = self
            .gl_surface
            .set_swap_interval(&self.gl_context, SwapInterval::Wait(NonZeroU32::MIN))
        {
            tracing::warn!("Failed to enable OpenGL vsync: {error}");
        }
        unsafe { BindFramebuffer(FRAMEBUFFER, self.fb_info.fboid) };
        self.gr_context.reset(None);

        tracing::info!(
            chosen = ?self.window_target.as_ref().map(|target| target.strategy),
            ?results,
            window_visible = window.is_visible(),
            vulkan_modules = ?wgl::loaded_vulkan_modules(),
            "OpenGL window framebuffer strategies"
        );
    }

    /// Log which other windows and pixel formats take draws to their default framebuffer.
    #[cfg(target_os = "windows")]
    fn probe_window_framebuffers(&mut self, window: &Window) {
        let RawContext::Wgl(context) = self.gl_context.raw_context() else {
            return;
        };
        let Some(pixel_format) = self.pixel_format else {
            return;
        };
        let Ok(raw_window_handle::RawWindowHandle::Win32(handle)) =
            window.window_handle().map(|handle| handle.as_raw())
        else {
            return;
        };
        let hwnd = handle.hwnd.get() as wgl::HWND;
        let (formats, results) = wgl::probe_window_framebuffers(hwnd, context, pixel_format);

        if let Err(error) = self.gl_context.make_current(&self.gl_surface) {
            tracing::error!("Failed to make the OpenGL context current: {error}");
        }
        unsafe { BindFramebuffer(FRAMEBUFFER, self.fb_info.fboid) };
        self.gr_context.reset(None);

        tracing::info!(?formats, ?results, "OpenGL window framebuffer probes");
    }

    /// Render offscreen and present through GDI from now on.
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
                    width = size.width,
                    height = size.height,
                    "OpenGL window framebuffer is dead, presenting through readback and GDI"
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

    /// Clear the default framebuffer with plain GL and read one pixel back, bypassing Skia.
    /// Returns whether the default framebuffer took the clear.
    fn raw_clear_test(&mut self) -> bool {
        let (x, y) = (self.surface.width() / 2, self.surface.height() / 2);
        let default_framebuffer = unsafe { default_clear_and_read(x, y, self.fb_info.fboid) };
        #[cfg(target_os = "windows")]
        let driver_entry_points = unsafe { wgl::driver_clear_and_read(x, y) };
        #[cfg(not(target_os = "windows"))]
        let driver_entry_points: Option<([u8; 4], GLenum)> = None;
        let offscreen_framebuffer = unsafe { offscreen_clear_and_read() };
        unsafe { BindFramebuffer(FRAMEBUFFER, self.fb_info.fboid) };
        #[cfg(target_os = "windows")]
        let clip_box = wgl::current_clip_box();
        #[cfg(not(target_os = "windows"))]
        let clip_box: Option<(i32, [i32; 4])> = None;

        tracing::info!(
            expected = ?CLEAR_COLOR,
            default_framebuffer = ?pixel_result(default_framebuffer),
            driver_entry_points = ?driver_entry_points.map(pixel_result),
            offscreen_framebuffer = ?offscreen_framebuffer.map(pixel_result),
            ?clip_box,
            "OpenGL raw clear test"
        );
        self.gr_context.reset(None);
        is_expected(default_framebuffer)
    }

    pub fn resize(&mut self, size: PhysicalSize<u32>) {
        #[cfg(target_os = "windows")]
        if let Some(target) = &self.window_target {
            target.resize(size);
        }
        #[cfg(target_os = "windows")]
        if self.readback.is_some() {
            self.make_current();
        }
        #[cfg(target_os = "windows")]
        if let Some(readback) = &mut self.readback {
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

    fn wrap_surface(&mut self, size: PhysicalSize<u32>) -> Option<SkiaSurface> {
        // The readback framebuffer is read top row first, so Skia draws it unflipped.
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
        #[cfg(target_os = "windows")]
        let composition = wgl::CompositionQuery::new();

        configs
            .min_by_key(|config| {
                let supports_transparency =
                    transparent && config.supports_transparency().unwrap_or(false);
                #[cfg(target_os = "windows")]
                let supports_composition = composition.supports(config);
                #[cfg(not(target_os = "windows"))]
                let supports_composition = true;

                (
                    !config.hardware_accelerated(),
                    !supports_composition,
                    !supports_transparency,
                    config.num_samples(),
                    config.color_buffer_type()
                        != Some(ColorBufferType::Rgb {
                            r_size: 8,
                            g_size: 8,
                            b_size: 8,
                        }),
                )
            })
            .expect("at least one OpenGL config")
    }
}

fn proc_address(display: &Display, name: &str) -> *const c_void {
    let Ok(name) = CString::new(name) else {
        return std::ptr::null();
    };
    #[cfg(target_os = "windows")]
    if let Display::Wgl(_) = display {
        return wgl::proc_address(display, &name);
    }
    display.get_proc_address(&name)
}

const CLEAR_COLOR: [u8; 4] = [64, 128, 191, 255];

fn is_expected((pixel, error): ([u8; 4], GLenum)) -> bool {
    error == NO_ERROR
        && pixel
            .iter()
            .zip(CLEAR_COLOR)
            .all(|(channel, expected)| channel.abs_diff(expected) <= 2)
}

unsafe fn default_clear_and_read(x: GLint, y: GLint, fboid: GLuint) -> ([u8; 4], GLenum) {
    unsafe {
        BindFramebuffer(FRAMEBUFFER, fboid);
        clear_and_read(
            x,
            y,
            |mask| Clear(mask),
            |x, y, pixel| ReadPixels(x, y, 1, 1, RGBA, UNSIGNED_BYTE, pixel.cast()),
        )
    }
}

fn pixel_result((pixel, error): ([u8; 4], GLenum)) -> String {
    format!("{pixel:?} error={error:#06x}")
}

unsafe fn clear_and_read(
    x: GLint,
    y: GLint,
    clear: impl Fn(GLbitfield),
    read: impl Fn(GLint, GLint, *mut u8),
) -> ([u8; 4], GLenum) {
    let mut pixel = [0xA5u8; 4];
    unsafe {
        while GetError() != NO_ERROR {}
        BindBuffer(PIXEL_PACK_BUFFER, 0);
        Disable(SCISSOR_TEST);
        ColorMask(TRUE, TRUE, TRUE, TRUE);
        ClearColor(0.25, 0.5, 0.75, 1.0);
        clear(COLOR_BUFFER_BIT);
        read(x, y, pixel.as_mut_ptr());
        (pixel, GetError())
    }
}

unsafe fn offscreen_clear_and_read() -> Option<([u8; 4], GLenum)> {
    unsafe {
        let (mut renderbuffer, mut framebuffer) = (0, 0);
        GenRenderbuffers(1, &mut renderbuffer);
        BindRenderbuffer(RENDERBUFFER, renderbuffer);
        RenderbufferStorage(RENDERBUFFER, RGBA8, 1, 1);
        GenFramebuffers(1, &mut framebuffer);
        BindFramebuffer(FRAMEBUFFER, framebuffer);
        FramebufferRenderbuffer(FRAMEBUFFER, COLOR_ATTACHMENT0, RENDERBUFFER, renderbuffer);
        let result = (CheckFramebufferStatus(FRAMEBUFFER) == FRAMEBUFFER_COMPLETE).then(|| {
            clear_and_read(
                0,
                0,
                |mask| Clear(mask),
                |x, y, pixel| ReadPixels(x, y, 1, 1, RGBA, UNSIGNED_BYTE, pixel.cast()),
            )
        });
        BindFramebuffer(FRAMEBUFFER, 0);
        DeleteFramebuffers(1, &framebuffer);
        DeleteRenderbuffers(1, &renderbuffer);
        result
    }
}

/// Log the GL state that decides whether draws reach the window, draining pending GL errors.
fn log_gl_state(frame: u64, stage: &'static str) {
    let get = |name: GLenum| {
        let mut value: GLint = 0;
        unsafe { GetIntegerv(name, &mut value) };
        format!("{value:#x}")
    };
    let mut errors = Vec::new();
    while errors.len() < 16 {
        let error = unsafe { GetError() };
        if error == NO_ERROR {
            break;
        }
        errors.push(format!("{error:#06x}"));
    }
    let framebuffer_status = unsafe { CheckFramebufferStatus(FRAMEBUFFER) };

    tracing::info!(
        frame,
        stage,
        ?errors,
        framebuffer_status = format!("{framebuffer_status:#06x}"),
        draw_framebuffer = get(DRAW_FRAMEBUFFER_BINDING),
        read_framebuffer = get(READ_FRAMEBUFFER_BINDING),
        draw_buffer = get(DRAW_BUFFER),
        read_buffer = get(READ_BUFFER),
        window_pixel_format = ?wgl_window_pixel_format(),
        "OpenGL state"
    );
}

/// The pixel format of the device context the current WGL context draws to.
#[cfg(target_os = "windows")]
fn wgl_window_pixel_format() -> Option<i32> {
    use windows_sys::Win32::Graphics::OpenGL::{
        GetPixelFormat,
        wglGetCurrentDC,
    };

    let hdc = unsafe { wglGetCurrentDC() };
    (!hdc.is_null()).then(|| unsafe { GetPixelFormat(hdc) })
}

#[cfg(not(target_os = "windows"))]
fn wgl_window_pixel_format() -> Option<i32> {
    None
}

#[cfg(target_os = "windows")]
mod wgl {
    use std::{
        ffi::{
            CStr,
            c_void,
        },
        mem,
        ptr,
    };

    use gl::types::{
        GLbitfield,
        GLenum,
        GLint,
    };
    use glutin::{
        config::{
            AsRawConfig,
            Config,
            RawConfig,
        },
        display::{
            Display,
            GlDisplay,
        },
    };
    pub(super) use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::{
        Foundation::{
            LPARAM,
            LRESULT,
            POINT,
            RECT,
            WPARAM,
        },
        Graphics::{
            Dwm::DwmFlush,
            Gdi::{
                CLR_INVALID,
                ClientToScreen,
                GetClipBox,
                GetDC,
                GetPixel,
                HDC,
                ReleaseDC,
                UpdateWindow,
            },
            OpenGL::{
                ChoosePixelFormat,
                DescribePixelFormat,
                HGLRC,
                PFD_DOUBLEBUFFER,
                PFD_DRAW_TO_WINDOW,
                PFD_GENERIC_FORMAT,
                PFD_MAIN_PLANE,
                PFD_SUPPORT_COMPOSITION,
                PFD_SUPPORT_OPENGL,
                PFD_TYPE_RGBA,
                PIXELFORMATDESCRIPTOR,
                SetPixelFormat,
                SwapBuffers,
                wglCreateContext,
                wglDeleteContext,
                wglGetCurrentContext,
                wglGetCurrentDC,
                wglGetProcAddress,
                wglMakeCurrent,
            },
        },
        System::LibraryLoader::{
            GetModuleHandleA,
            GetModuleHandleW,
            GetProcAddress,
        },
        UI::WindowsAndMessaging::{
            CS_HREDRAW,
            CS_OWNDC,
            CS_VREDRAW,
            CreateWindowExW,
            DefWindowProcW,
            DestroyWindow,
            GWL_EXSTYLE,
            GWL_STYLE,
            GetClientRect,
            GetWindowLongW,
            HTTRANSPARENT,
            RegisterClassExW,
            SW_SHOWNOACTIVATE,
            SWP_NOACTIVATE,
            SWP_NOMOVE,
            SWP_NOZORDER,
            SetWindowPos,
            ShowWindow,
            WINDOW_EX_STYLE,
            WINDOW_STYLE,
            WM_NCHITTEST,
            WNDCLASSEXW,
            WS_CHILD,
            WS_CLIPSIBLINGS,
            WS_EX_APPWINDOW,
            WS_EX_NOACTIVATE,
            WS_EX_NOPARENTNOTIFY,
            WS_EX_TOOLWINDOW,
            WS_MAXIMIZE,
            WS_MINIMIZE,
            WS_POPUP,
            WS_VISIBLE,
        },
    };
    use winit::dpi::PhysicalSize;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum Strategy {
        /// Rebind the context to a fresh DC of the same window.
        FreshDc,
        /// Draw to a child window of a CS_OWNDC class covering the client area.
        OwnDcChild,
    }

    impl Strategy {
        pub(super) const ALL: [Self; 2] = [Self::FreshDc, Self::OwnDcChild];
    }

    pub(super) struct WindowTarget {
        pub(super) strategy: Strategy,
        hwnd: HWND,
        hdc: HDC,
        child: bool,
    }

    impl WindowTarget {
        pub(super) fn new(
            strategy: Strategy,
            parent: HWND,
            pixel_format: i32,
            size: PhysicalSize<u32>,
        ) -> Result<Self, String> {
            let (hwnd, child) = match strategy {
                Strategy::FreshDc => (parent, false),
                Strategy::OwnDcChild => (create_child_window(parent, size)?, true),
            };
            let hdc = unsafe { GetDC(hwnd) };
            let target = Self {
                strategy,
                hwnd,
                hdc,
                child,
            };
            if hdc.is_null() {
                return Err(format!("GetDC failed: {}", last_error()));
            }
            if child {
                let mut descriptor: PIXELFORMATDESCRIPTOR = unsafe { mem::zeroed() };
                unsafe {
                    DescribePixelFormat(
                        hdc,
                        pixel_format,
                        mem::size_of::<PIXELFORMATDESCRIPTOR>() as u32,
                        &mut descriptor,
                    )
                };
                if unsafe { SetPixelFormat(hdc, pixel_format, &descriptor) } == 0 {
                    return Err(format!("SetPixelFormat failed: {}", last_error()));
                }
            }
            Ok(target)
        }

        pub(super) fn is_current(&self, context: *const c_void) -> bool {
            unsafe { ptr::eq(wglGetCurrentContext(), context) && wglGetCurrentDC() == self.hdc }
        }

        pub(super) fn make_current(&self, context: *const c_void) -> Result<(), String> {
            if unsafe { wglMakeCurrent(self.hdc, context as _) } == 0 {
                return Err(last_error());
            }
            Ok(())
        }

        pub(super) fn swap_buffers(&self) -> Result<(), String> {
            if unsafe { SwapBuffers(self.hdc) } == 0 {
                return Err(last_error());
            }
            Ok(())
        }

        pub(super) fn resize(&self, size: PhysicalSize<u32>) {
            if self.child {
                unsafe {
                    SetWindowPos(
                        self.hwnd,
                        ptr::null_mut(),
                        0,
                        0,
                        size.width as i32,
                        size.height as i32,
                        SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE,
                    )
                };
            }
        }
    }

    impl Drop for WindowTarget {
        fn drop(&mut self) {
            unsafe {
                if !self.hdc.is_null() {
                    if wglGetCurrentDC() == self.hdc {
                        wglMakeCurrent(ptr::null_mut(), ptr::null_mut());
                    }
                    ReleaseDC(self.hwnd, self.hdc);
                }
                if self.child {
                    DestroyWindow(self.hwnd);
                }
            }
        }
    }

    fn last_error() -> String {
        std::io::Error::last_os_error().to_string()
    }

    unsafe extern "system" fn child_window_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        // Let the parent winit window receive all mouse input.
        if msg == WM_NCHITTEST {
            return HTTRANSPARENT as LRESULT;
        }
        unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
    }

    fn create_child_window(parent: HWND, size: PhysicalSize<u32>) -> Result<HWND, String> {
        create_window(
            WS_EX_NOPARENTNOTIFY,
            WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS,
            (0, 0),
            size,
            parent,
        )
    }

    fn create_window(
        ex_style: WINDOW_EX_STYLE,
        style: WINDOW_STYLE,
        (x, y): (i32, i32),
        size: PhysicalSize<u32>,
        parent: HWND,
    ) -> Result<HWND, String> {
        let class_name: Vec<u16> = "FreyaOpenGLSurface\0".encode_utf16().collect();
        let instance = unsafe { GetModuleHandleW(ptr::null()) };
        let class = WNDCLASSEXW {
            cbSize: mem::size_of::<WNDCLASSEXW>() as u32,
            style: CS_OWNDC | CS_HREDRAW | CS_VREDRAW,
            lpfnWndProc: Some(child_window_proc),
            hInstance: instance,
            lpszClassName: class_name.as_ptr(),
            ..unsafe { mem::zeroed() }
        };
        // Fails harmlessly when the class is already registered.
        unsafe { RegisterClassExW(&class) };

        let hwnd = unsafe {
            CreateWindowExW(
                ex_style,
                class_name.as_ptr(),
                ptr::null(),
                style,
                x,
                y,
                size.width as i32,
                size.height as i32,
                parent,
                ptr::null_mut(),
                instance,
                ptr::null(),
            )
        };
        if hwnd.is_null() {
            return Err(format!("CreateWindowExW failed: {}", last_error()));
        }
        Ok(hwnd)
    }

    #[derive(Debug, Clone, Copy)]
    enum ProbeWindow {
        /// Small owned popup window.
        TopLevelSmall,
        /// Owned popup window covering the client area of the window.
        TopLevelFull,
        /// Small owned window with the styles of the window.
        TopLevelWindowStyles,
        /// Small child window.
        ChildSmall,
    }

    struct OwnedWindow(HWND);

    impl Drop for OwnedWindow {
        fn drop(&mut self) {
            unsafe { DestroyWindow(self.0) };
        }
    }

    const PROBE_SIZE: PhysicalSize<u32> = PhysicalSize::new(256, 256);

    fn create_probe_window(kind: ProbeWindow, parent: HWND) -> Result<OwnedWindow, String> {
        let mut client: RECT = unsafe { mem::zeroed() };
        unsafe { GetClientRect(parent, &mut client) };
        let mut origin = POINT { x: 0, y: 0 };
        unsafe { ClientToScreen(parent, &mut origin) };
        let origin = (origin.x, origin.y);
        let popup_ex_style = WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;

        let hwnd = match kind {
            ProbeWindow::TopLevelSmall => {
                create_window(popup_ex_style, WS_POPUP, origin, PROBE_SIZE, parent)
            }
            ProbeWindow::TopLevelFull => create_window(
                popup_ex_style,
                WS_POPUP,
                origin,
                PhysicalSize::new(
                    (client.right - client.left).max(1) as u32,
                    (client.bottom - client.top).max(1) as u32,
                ),
                parent,
            ),
            ProbeWindow::TopLevelWindowStyles => {
                let style = unsafe { GetWindowLongW(parent, GWL_STYLE) } as WINDOW_STYLE;
                let ex_style = unsafe { GetWindowLongW(parent, GWL_EXSTYLE) } as WINDOW_EX_STYLE;
                create_window(
                    (ex_style & !WS_EX_APPWINDOW) | WS_EX_NOACTIVATE,
                    style & !(WS_VISIBLE | WS_MAXIMIZE | WS_MINIMIZE | WS_CHILD),
                    origin,
                    PROBE_SIZE,
                    parent,
                )
            }
            ProbeWindow::ChildSmall => create_window(
                WS_EX_NOPARENTNOTIFY,
                WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS,
                (0, 0),
                PROBE_SIZE,
                parent,
            ),
        }?;
        if !matches!(kind, ProbeWindow::ChildSmall) {
            unsafe { ShowWindow(hwnd, SW_SHOWNOACTIVATE) };
        }
        unsafe { UpdateWindow(hwnd) };
        Ok(OwnedWindow(hwnd))
    }

    fn describe_pixel_format(hdc: HDC, pixel_format: i32) -> Option<PIXELFORMATDESCRIPTOR> {
        let mut descriptor: PIXELFORMATDESCRIPTOR = unsafe { mem::zeroed() };
        let described = unsafe {
            DescribePixelFormat(
                hdc,
                pixel_format,
                mem::size_of::<PIXELFORMATDESCRIPTOR>() as u32,
                &mut descriptor,
            )
        };
        (described != 0).then_some(descriptor)
    }

    /// Pixel formats other drivers commonly end up with: the legacy `ChoosePixelFormat` pick
    /// for a GLFW-like request, and the first accelerated double-buffered RGBA8 window format.
    fn alternative_pixel_formats(hdc: HDC, current: i32) -> Vec<i32> {
        let wanted = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
        let request = PIXELFORMATDESCRIPTOR {
            nSize: mem::size_of::<PIXELFORMATDESCRIPTOR>() as u16,
            nVersion: 1,
            dwFlags: wanted,
            iPixelType: PFD_TYPE_RGBA,
            cColorBits: 32,
            cAlphaBits: 8,
            cDepthBits: 24,
            cStencilBits: 8,
            iLayerType: PFD_MAIN_PLANE as u8,
            ..unsafe { mem::zeroed() }
        };
        let chosen = unsafe { ChoosePixelFormat(hdc, &request) };
        let count = unsafe {
            DescribePixelFormat(
                hdc,
                1,
                mem::size_of::<PIXELFORMATDESCRIPTOR>() as u32,
                ptr::null_mut(),
            )
        };
        let first_plain = (1..=count).find(|&index| {
            describe_pixel_format(hdc, index).is_some_and(|descriptor| {
                descriptor.dwFlags & wanted == wanted
                    && descriptor.dwFlags & PFD_GENERIC_FORMAT == 0
                    && descriptor.iPixelType == PFD_TYPE_RGBA
                    && descriptor.cColorBits >= 24
                    && descriptor.cRedBits == 8
            })
        });

        let mut formats = Vec::new();
        for format in [Some(chosen), first_plain].into_iter().flatten() {
            if format > 0 && format != current && !formats.contains(&format) {
                formats.push(format);
            }
        }
        formats
    }

    fn format_summary(hdc: HDC, pixel_format: i32) -> String {
        match describe_pixel_format(hdc, pixel_format) {
            Some(descriptor) => format!(
                "fmt{pixel_format} flags={:#x} color={} alpha={} depth={} stencil={} accum={} aux={}",
                descriptor.dwFlags,
                descriptor.cColorBits,
                descriptor.cAlphaBits,
                descriptor.cDepthBits,
                descriptor.cStencilBits,
                descriptor.cAccumBits,
                descriptor.cAuxBuffers,
            ),
            None => format!("fmt{pixel_format} not describable: {}", last_error()),
        }
    }

    /// Clear and read one pixel of a probe window's default framebuffer. Uses `shared` when
    /// the window has its pixel format, otherwise a fresh legacy context.
    fn probe_window(
        window: &OwnedWindow,
        pixel_format: i32,
        shared: Option<*const c_void>,
    ) -> Result<String, String> {
        let hdc = unsafe { GetDC(window.0) };
        if hdc.is_null() {
            return Err(format!("GetDC failed: {}", last_error()));
        }
        let result = (|| {
            let descriptor = describe_pixel_format(hdc, pixel_format)
                .ok_or_else(|| format!("DescribePixelFormat failed: {}", last_error()))?;
            if unsafe { SetPixelFormat(hdc, pixel_format, &descriptor) } == 0 {
                return Err(format!("SetPixelFormat failed: {}", last_error()));
            }
            let context = match shared {
                Some(context) => context as HGLRC,
                None => {
                    let context = unsafe { wglCreateContext(hdc) };
                    if context.is_null() {
                        return Err(format!("wglCreateContext failed: {}", last_error()));
                    }
                    context
                }
            };
            let result = if unsafe { wglMakeCurrent(hdc, context) } == 0 {
                Err(format!("wglMakeCurrent failed: {}", last_error()))
            } else {
                let mut client: RECT = unsafe { mem::zeroed() };
                unsafe { GetClientRect(window.0, &mut client) };
                let pixel = unsafe {
                    legacy_clear_and_read(
                        (client.right - client.left) / 2,
                        (client.bottom - client.top) / 2,
                    )
                };
                Ok(super::pixel_result(pixel))
            };
            unsafe {
                wglMakeCurrent(ptr::null_mut(), ptr::null_mut());
                if shared.is_none() {
                    wglDeleteContext(context);
                }
            }
            result
        })();
        unsafe { ReleaseDC(window.0, hdc) };
        result
    }

    /// Clear and read back with GL 1.1 calls only, which every context can dispatch.
    unsafe fn legacy_clear_and_read(x: GLint, y: GLint) -> ([u8; 4], GLenum) {
        let mut pixel = [0xA5u8; 4];
        unsafe {
            while gl::GetError() != gl::NO_ERROR {}
            gl::Disable(gl::SCISSOR_TEST);
            gl::ColorMask(gl::TRUE, gl::TRUE, gl::TRUE, gl::TRUE);
            gl::ClearColor(0.25, 0.5, 0.75, 1.0);
            gl::Clear(gl::COLOR_BUFFER_BIT);
            gl::ReadPixels(
                x,
                y,
                1,
                1,
                gl::RGBA,
                gl::UNSIGNED_BYTE,
                pixel.as_mut_ptr().cast(),
            );
            (pixel, gl::GetError())
        }
    }

    /// Clear and read the default framebuffer of fresh windows of several kinds and pixel
    /// formats, to tell a dead window apart from a dead pixel format or a dead process.
    /// Leaves no context current.
    pub(super) fn probe_window_framebuffers(
        parent: HWND,
        context: *const c_void,
        pixel_format: i32,
    ) -> (Vec<String>, Vec<String>) {
        let screen = unsafe { GetDC(ptr::null_mut()) };
        let alternatives = alternative_pixel_formats(screen, pixel_format);
        let formats = std::iter::once(pixel_format)
            .chain(alternatives.iter().copied())
            .map(|format| format_summary(screen, format))
            .collect();
        unsafe { ReleaseDC(ptr::null_mut(), screen) };

        let mut probes = vec![
            (ProbeWindow::TopLevelSmall, pixel_format),
            (ProbeWindow::TopLevelFull, pixel_format),
            (ProbeWindow::TopLevelWindowStyles, pixel_format),
            (ProbeWindow::ChildSmall, pixel_format),
        ];
        for &format in &alternatives {
            probes.push((ProbeWindow::TopLevelSmall, format));
            probes.push((ProbeWindow::ChildSmall, format));
        }
        let windows = probes
            .iter()
            .map(|&(kind, _)| create_probe_window(kind, parent))
            .collect::<Vec<_>>();
        unsafe { DwmFlush() };

        let results = probes
            .iter()
            .zip(&windows)
            .map(|(&(kind, format), window)| {
                let shared = (format == pixel_format).then_some(context);
                let result = window
                    .as_ref()
                    .map_err(Clone::clone)
                    .and_then(|window| probe_window(window, format, shared));
                match result {
                    Ok(pixel) => format!("{kind:?} fmt{format}: {pixel}"),
                    Err(error) => format!("{kind:?} fmt{format}: {error}"),
                }
            })
            .collect();
        (formats, results)
    }

    /// The color DWM shows at the center of the window's client area, read from the screen.
    pub(super) fn screen_center_pixel(window: &winit::window::Window) -> Option<[u8; 3]> {
        use raw_window_handle::{
            HasWindowHandle,
            RawWindowHandle,
        };

        let RawWindowHandle::Win32(handle) = window.window_handle().ok()?.as_raw() else {
            return None;
        };
        let hwnd = handle.hwnd.get() as HWND;
        let mut rect: RECT = unsafe { mem::zeroed() };
        if unsafe { GetClientRect(hwnd, &mut rect) } == 0 {
            return None;
        }
        let mut point = POINT {
            x: (rect.right - rect.left) / 2,
            y: (rect.bottom - rect.top) / 2,
        };
        unsafe { ClientToScreen(hwnd, &mut point) };
        let screen = unsafe { GetDC(ptr::null_mut()) };
        if screen.is_null() {
            return None;
        }
        let color = unsafe { GetPixel(screen, point.x, point.y) };
        unsafe { ReleaseDC(ptr::null_mut(), screen) };
        (color != CLR_INVALID).then_some([color as u8, (color >> 8) as u8, (color >> 16) as u8])
    }

    pub(super) fn loaded_vulkan_modules() -> Vec<&'static str> {
        ["vulkan-1.dll", "amdvlk64.dll"]
            .into_iter()
            .filter(|name| {
                let name: Vec<u16> = name.encode_utf16().chain([0]).collect();
                !unsafe { GetModuleHandleW(name.as_ptr()) }.is_null()
            })
            .collect()
    }

    const CORE_ENTRY_POINTS: [&CStr; 6] = [
        c"glClear",
        c"glReadPixels",
        c"glGetIntegerv",
        c"glDrawArrays",
        c"glDrawElements",
        c"glViewport",
    ];

    pub(super) fn proc_address(display: &Display, name: &CStr) -> *const c_void {
        let export = opengl32_export(name);
        if !export.is_null() {
            return export;
        }
        let address = display.get_proc_address(name);
        match address as isize {
            1 | 2 | 3 | -1 => ptr::null(),
            _ => address,
        }
    }

    fn opengl32_export(name: &CStr) -> *const c_void {
        let module = unsafe { GetModuleHandleA(c"opengl32.dll".as_ptr().cast()) };
        if module.is_null() {
            return ptr::null();
        }
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map_or(ptr::null(), |address| address as *const c_void)
    }

    fn driver_address(name: &CStr) -> *const c_void {
        unsafe { wglGetProcAddress(name.as_ptr().cast()) }
            .map_or(ptr::null(), |address| address as *const c_void)
    }

    pub(super) fn log_core_entry_points() {
        let overridden = CORE_ENTRY_POINTS
            .iter()
            .filter_map(|name| {
                let driver = driver_address(name);
                (!driver.is_null() && driver != opengl32_export(name))
                    .then(|| format!("{}={:#x}", name.to_string_lossy(), driver as usize))
            })
            .collect::<Vec<_>>();
        tracing::info!(?overridden, "WGL driver entry points for GL 1.1 functions");
    }

    pub(super) unsafe fn driver_clear_and_read(x: GLint, y: GLint) -> Option<([u8; 4], GLenum)> {
        type ClearFn = unsafe extern "system" fn(GLbitfield);
        type ReadPixelsFn =
            unsafe extern "system" fn(GLint, GLint, i32, i32, GLenum, GLenum, *mut c_void);

        let callable = |address: *const c_void| !matches!(address as isize, -1..=3);
        let (clear, read) = (driver_address(c"glClear"), driver_address(c"glReadPixels"));
        if !callable(clear) || !callable(read) {
            return None;
        }
        let clear: ClearFn = unsafe { mem::transmute(clear) };
        let read: ReadPixelsFn = unsafe { mem::transmute(read) };
        Some(unsafe {
            gl::ClearColor(0.0, 0.0, 0.0, 0.0);
            gl::Clear(gl::COLOR_BUFFER_BIT);
            super::clear_and_read(
                x,
                y,
                |mask| clear(mask),
                |x, y, pixel| read(x, y, 1, 1, gl::RGBA, gl::UNSIGNED_BYTE, pixel.cast()),
            )
        })
    }

    pub(super) fn current_clip_box() -> Option<(i32, [i32; 4])> {
        let hdc = unsafe { wglGetCurrentDC() };
        if hdc.is_null() {
            return None;
        }
        let mut rect: RECT = unsafe { mem::zeroed() };
        let region = unsafe { GetClipBox(hdc, &mut rect) };
        Some((region, [rect.left, rect.top, rect.right, rect.bottom]))
    }

    pub(super) struct CompositionQuery {
        hdc: HDC,
    }

    impl CompositionQuery {
        pub(super) fn new() -> Self {
            Self {
                hdc: unsafe { GetDC(ptr::null_mut()) },
            }
        }

        pub(super) fn supports(&self, config: &Config) -> bool {
            let RawConfig::Wgl(index) = config.raw_config() else {
                return true;
            };
            if self.hdc.is_null() {
                return true;
            }

            let mut descriptor: PIXELFORMATDESCRIPTOR = unsafe { mem::zeroed() };
            let described = unsafe {
                DescribePixelFormat(
                    self.hdc,
                    index,
                    mem::size_of::<PIXELFORMATDESCRIPTOR>() as u32,
                    &mut descriptor,
                )
            };

            described == 0 || descriptor.dwFlags & PFD_SUPPORT_COMPOSITION != 0
        }
    }

    impl Drop for CompositionQuery {
        fn drop(&mut self) {
            if !self.hdc.is_null() {
                unsafe { ReleaseDC(ptr::null_mut(), self.hdc) };
            }
        }
    }
}
