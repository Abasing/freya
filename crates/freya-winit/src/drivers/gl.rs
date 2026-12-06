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
        ContextApi,
        ContextAttributesBuilder,
        GlProfile,
        NotCurrentGlContext,
        PossiblyCurrentContext,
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
}

impl Drop for OpenGLDriver {
    fn drop(&mut self) {
        if !self.gl_context.is_current() && self.gl_context.make_current(&self.gl_surface).is_err()
        {
            self.gr_context.abandon();
            return;
        }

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
        };

        Ok(driver)
    }

    pub fn present(
        &mut self,
        window: &Window,
        render: impl FnOnce(&mut SkiaSurface),
    ) -> Result<(), DriverError> {
        if !self.gl_context.is_current() {
            self.gl_context.make_current(&self.gl_surface).unwrap();
        }

        let frame = self.frames + 1;
        let sampled = SAMPLED_FRAMES.contains(&frame);
        if sampled {
            log_gl_state(frame, "before render");
        }
        if frame == 1 {
            self.raw_clear_test();
        }

        render(&mut self.surface);
        self.frames = frame;
        let sample = super::probe::sample_frame("OpenGL", frame, &mut self.surface, window);

        window.pre_present_notify();
        self.gr_context.flush_submit_and_sync_cpu();
        if let Err(error) = self.gl_surface.swap_buffers(&self.gl_context) {
            tracing::error!("Failed to swap buffers: {:?}", error);
        }
        if sampled {
            log_gl_state(frame, "after swap");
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

    /// Clear the default framebuffer with plain GL and read one pixel back, bypassing Skia.
    fn raw_clear_test(&mut self) {
        let (x, y) = (self.surface.width() / 2, self.surface.height() / 2);
        let default_framebuffer = unsafe {
            BindFramebuffer(FRAMEBUFFER, self.fb_info.fboid);
            clear_and_read(
                x,
                y,
                |mask| Clear(mask),
                |x, y, pixel| ReadPixels(x, y, 1, 1, RGBA, UNSIGNED_BYTE, pixel.cast()),
            )
        };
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
            expected = ?[64u8, 128, 191, 255],
            default_framebuffer = ?pixel_result(default_framebuffer),
            driver_entry_points = ?driver_entry_points.map(pixel_result),
            offscreen_framebuffer = ?offscreen_framebuffer.map(pixel_result),
            ?clip_box,
            "OpenGL raw clear test"
        );
        self.gr_context.reset(None);
    }

    pub fn resize(&mut self, size: PhysicalSize<u32>) {
        let render_target = backend_render_targets::make_gl(
            (size.width as i32, size.height as i32),
            self.num_samples,
            self.stencil_size,
            self.fb_info,
        );
        let surface = wrap_render_target(
            &mut self.gr_context,
            &render_target,
            SurfaceOrigin::BottomLeft,
            ColorType::RGBA8888,
        )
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
    use windows_sys::Win32::{
        Foundation::RECT,
        Graphics::{
            Gdi::{
                GetClipBox,
                GetDC,
                HDC,
                ReleaseDC,
            },
            OpenGL::{
                DescribePixelFormat,
                PFD_SUPPORT_COMPOSITION,
                PIXELFORMATDESCRIPTOR,
                wglGetCurrentDC,
                wglGetProcAddress,
            },
        },
        System::LibraryLoader::{
            GetModuleHandleA,
            GetProcAddress,
        },
    };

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

        let callable = |address: *const c_void| !matches!(address as isize, 0..=3 | -1);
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
