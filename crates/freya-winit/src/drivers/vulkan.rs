use std::{
    cell::RefCell,
    ffi::{
        CStr,
        CString,
        c_char,
    },
    mem::ManuallyDrop,
    ptr,
    rc::{
        Rc,
        Weak,
    },
};

use ash::{
    Device,
    Entry,
    Instance,
    khr::{
        surface::Instance as InstanceSurfaceFns,
        swapchain::Device as DeviceSwapchainFns,
    },
    vk::{
        API_VERSION_1_0,
        ApplicationInfo,
        ColorSpaceKHR,
        CompositeAlphaFlagsKHR,
        DeviceCreateInfo,
        DeviceQueueCreateInfo,
        Extent2D,
        Fence,
        FenceCreateFlags,
        FenceCreateInfo,
        Format,
        Handle,
        Image,
        ImageCreateFlags,
        ImageTiling,
        ImageType,
        ImageUsageFlags,
        InstanceCreateInfo,
        KHR_SWAPCHAIN_NAME,
        PhysicalDevice,
        PhysicalDeviceFeatures,
        PhysicalDeviceType,
        PresentInfoKHR,
        PresentModeKHR,
        QUEUE_FAMILY_IGNORED,
        Queue,
        QueueFlags,
        Semaphore,
        SemaphoreCreateInfo,
        SharingMode,
        SurfaceFormatKHR,
        SurfaceKHR,
        SurfaceTransformFlagsKHR,
        SwapchainCreateInfoKHR,
        SwapchainKHR,
        api_version_major,
        api_version_minor,
        api_version_patch,
        make_api_version,
    },
};
use ash_window::enumerate_required_extensions;
use freya_engine::prelude::{
    ColorType,
    DirectContext,
    Surface as SkiaSurface,
    SurfaceOrigin,
    backend_render_targets,
    direct_contexts,
    gpu::{
        ContextOptions,
        FlushInfo,
        SemaphoresSubmitted,
        backend_semaphores,
    },
    vk,
};
use raw_window_handle::{
    HasDisplayHandle,
    HasWindowHandle,
    RawDisplayHandle,
};
use rustc_hash::FxHashMap;
use winit::{
    dpi::PhysicalSize,
    event_loop::ActiveEventLoop,
    window::{
        Window,
        WindowAttributes,
    },
};

use crate::{
    config::GpuPreference,
    drivers::{
        DriverError,
        surface::wrap_render_target,
    },
};

/// Vulkan device extensions used by Skia.
const DEVICE_EXTENSIONS: &[&CStr] = &[KHR_SWAPCHAIN_NAME];

/// Name the failing Vulkan call in init errors, since a bare `VkResult` does not say which step failed.
fn vk_step(step: &'static str) -> impl FnOnce(ash::vk::Result) -> Box<dyn std::error::Error> {
    move |result| format!("{step} failed with {result:?} ({result})").into()
}

/// Run `f` with the Vulkan loader's implicit layers turned off, except AMD's GPU switching layer.
///
/// Overlay and capture tools (Steam, Epic Online Services, Medal, OBS) register implicit layers
/// that load into every Vulkan app, whether or not the tool is running. The variables are restored
/// afterwards so processes launched later, like the game, keep their layers.
#[cfg(target_os = "windows")]
pub(super) fn with_implicit_layers_disabled<T>(f: impl FnOnce() -> T) -> T {
    const VARS: [(&str, &str); 2] = [
        ("VK_LOADER_LAYERS_DISABLE", "~implicit~"),
        (
            "VK_LOADER_LAYERS_ALLOW",
            "VK_LAYER_AMD_switchable_graphics*",
        ),
    ];

    let previous = VARS.map(|(name, _)| std::env::var_os(name));
    // SAFETY: the Win32 environment block is locked by the OS, and this runs on the event loop
    // thread before any other thread reads these loader variables.
    for (name, value) in VARS {
        unsafe { std::env::set_var(name, value) };
    }
    let result = f();
    for ((name, _), value) in VARS.iter().zip(previous) {
        match value {
            Some(value) => unsafe { std::env::set_var(name, value) },
            None => unsafe { std::env::remove_var(name) },
        }
    }
    result
}

/// DRM device major and minor numbers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DrmDevice(pub u32, pub u32);

/// Weak references to Vulkan contexts shared by GPU selection policy.
#[derive(Default)]
pub struct SharedVulkan {
    contexts: FxHashMap<GpuPreference, Weak<VulkanInner>>,
    #[cfg(target_os = "linux")]
    compositor_device: std::cell::OnceCell<Option<DrmDevice>>,
}

impl SharedVulkan {
    /// Get or create the shared context and window surface.
    fn acquire(
        &mut self,
        window: &Window,
        gpu_resource_cache_limit: usize,
        gpu_preference: GpuPreference,
    ) -> Result<(Rc<VulkanInner>, SurfaceKHR), Box<dyn std::error::Error>> {
        if let Some(inner) = self.contexts.get(&gpu_preference).and_then(Weak::upgrade) {
            let surface = inner.create_presentable_surface(window)?;
            tracing::info!(gpu = %inner.gpu_name, "Reusing Vulkan GPU context");
            return Ok((inner, surface));
        }

        #[cfg(target_os = "linux")]
        let compositor_device = if gpu_preference == GpuPreference::Auto
            && matches!(
                window.display_handle()?.as_raw(),
                RawDisplayHandle::Wayland(_)
            ) {
            Some(
                self.compositor_device
                    .get_or_init(|| crate::drivers::wayland_gpu::preferred_device(window))
                    .ok_or("Wayland's preferred GPU is unavailable, trying OpenGL")?,
            )
        } else {
            None
        };
        #[cfg(target_os = "windows")]
        let compositor_device = None;

        tracing::info!(?gpu_preference, ?compositor_device, "Selecting Vulkan GPU");

        let (inner, surface) = VulkanInner::new(
            window,
            gpu_resource_cache_limit,
            gpu_preference,
            compositor_device,
        )?;
        self.contexts.insert(gpu_preference, Rc::downgrade(&inner));

        Ok((inner, surface))
    }
}

/// Shared Vulkan and Skia state.
struct VulkanInner {
    entry: Entry,
    instance: Instance,
    surface_fns: InstanceSurfaceFns,
    swapchain_fns: DeviceSwapchainFns,
    physical_device: PhysicalDevice,
    queue_family_index: u32,
    device: Device,
    queue: Queue,
    gr_context: RefCell<ManuallyDrop<DirectContext>>,
    gpu_name: String,
}

impl Drop for VulkanInner {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            // Drop Skia before the Vulkan device.
            ManuallyDrop::drop(self.gr_context.get_mut());
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

impl VulkanInner {
    /// Create shared Vulkan and Skia state.
    fn new(
        window: &Window,
        gpu_resource_cache_limit: usize,
        gpu_preference: GpuPreference,
        compositor_device: Option<DrmDevice>,
    ) -> Result<(Rc<Self>, SurfaceKHR), Box<dyn std::error::Error>> {
        let entry = unsafe { Entry::load() }
            .map_err(|error| format!("Loading the Vulkan library failed: {error}"))?;

        // Use the Vulkan loader's API version for Skia.
        let api_version = unsafe { entry.try_enumerate_instance_version() }
            .map_err(vk_step("vkEnumerateInstanceVersion"))?
            .unwrap_or(API_VERSION_1_0);
        if compositor_device.is_some() && api_version < ash::vk::API_VERSION_1_1 {
            return Err("Matching Wayland's GPU requires Vulkan 1.1".into());
        }

        let instance_extensions = enumerate_required_extensions(window.display_handle()?.as_raw())
            .map_err(vk_step("Querying required Vulkan surface extensions"))?;
        let instance = create_instance(&entry, instance_extensions, api_version)?;
        let surface_fns = InstanceSurfaceFns::new(&entry, &instance);
        let surface = match create_window_surface(&entry, &instance, window) {
            Ok(surface) => surface,
            Err(error) => {
                unsafe { instance.destroy_instance(None) };
                return Err(error);
            }
        };

        let (physical_device, queue_family_index, gpu_name) = match pick_physical_device(
            &instance,
            &surface_fns,
            surface,
            gpu_preference,
            compositor_device,
        ) {
            Ok(device) => device,
            Err(error) => {
                unsafe {
                    surface_fns.destroy_surface(surface, None);
                    instance.destroy_instance(None);
                }
                return Err(error);
            }
        };

        let (device, queue) =
            match create_logical_device(&instance, physical_device, queue_family_index) {
                Ok(device) => device,
                Err(error) => {
                    unsafe {
                        surface_fns.destroy_surface(surface, None);
                        instance.destroy_instance(None);
                    }
                    return Err(error);
                }
            };

        let gr_context = match create_gr_context(
            &entry,
            &instance,
            physical_device,
            &device,
            queue,
            queue_family_index,
            gpu_resource_cache_limit,
            instance_extensions,
            api_version,
        ) {
            Ok(gr_context) => gr_context,
            Err(error) => {
                unsafe {
                    device.destroy_device(None);
                    surface_fns.destroy_surface(surface, None);
                    instance.destroy_instance(None);
                }
                return Err(error);
            }
        };

        let swapchain_fns = DeviceSwapchainFns::new(&instance, &device);

        let inner = Rc::new(Self {
            entry,
            instance,
            surface_fns,
            swapchain_fns,
            physical_device,
            queue_family_index,
            device,
            queue,
            gr_context: RefCell::new(ManuallyDrop::new(gr_context)),
            gpu_name,
        });

        Ok((inner, surface))
    }

    /// Create a presentable window surface.
    fn create_presentable_surface(
        &self,
        window: &Window,
    ) -> Result<SurfaceKHR, Box<dyn std::error::Error>> {
        let surface = self.create_surface(window)?;
        let supported = unsafe {
            self.surface_fns.get_physical_device_surface_support(
                self.physical_device,
                self.queue_family_index,
                surface,
            )
        };

        if !matches!(supported, Ok(true)) {
            unsafe { self.surface_fns.destroy_surface(surface, None) };
            return Err("the shared Vulkan device cannot present to this window".into());
        }

        Ok(surface)
    }

    fn create_surface(&self, window: &Window) -> Result<SurfaceKHR, Box<dyn std::error::Error>> {
        create_window_surface(&self.entry, &self.instance, window)
    }
}

fn create_window_surface(
    entry: &Entry,
    instance: &Instance,
    window: &Window,
) -> Result<SurfaceKHR, Box<dyn std::error::Error>> {
    unsafe {
        ash_window::create_surface(
            entry,
            instance,
            window.display_handle()?.as_raw(),
            window.window_handle()?.as_raw(),
            None,
        )
    }
    .map_err(vk_step("Creating the Vulkan window surface"))
}

/// Graphics driver using Vulkan.
pub struct VulkanDriver {
    shared: Rc<VulkanInner>,
    surface: SurfaceKHR,
    swapchain: SwapchainKHR,
    swapchain_images: Vec<Image>,
    swapchain_extent: Extent2D,
    swapchain_format: Format,
    transparent: bool,
    wayland: bool,
    image_available_semaphore: Semaphore,
    render_finished_semaphores: Vec<Semaphore>,
    in_flight_fence: Fence,
    gpu_cache_purged: bool,
    frames: u64,
}

impl Drop for VulkanDriver {
    fn drop(&mut self) {
        // Flush pending Skia work.
        self.shared.gr_context.borrow_mut().flush_and_submit();
        let device = &self.shared.device;
        unsafe {
            let _ = device.device_wait_idle();
            device.destroy_semaphore(self.image_available_semaphore, None);
            for semaphore in &self.render_finished_semaphores {
                device.destroy_semaphore(*semaphore, None);
            }
            device.destroy_fence(self.in_flight_fence, None);
            self.shared
                .swapchain_fns
                .destroy_swapchain(self.swapchain, None);
            self.shared.surface_fns.destroy_surface(self.surface, None);
        }
    }
}

impl VulkanDriver {
    pub fn resource_cache_usage(&self) -> (usize, usize) {
        let gr_context = self.shared.gr_context.borrow();
        let usage = gr_context.resource_cache_usage();
        (usage.resource_bytes, gr_context.resource_cache_limit())
    }

    pub fn new(
        event_loop: &ActiveEventLoop,
        window_attributes: WindowAttributes,
        gpu_resource_cache_limit: usize,
        gpu_preference: GpuPreference,
        shared_context: &mut SharedVulkan,
    ) -> Result<(Self, Window), Box<dyn std::error::Error>> {
        let transparent = window_attributes.transparent;
        let window = event_loop.create_window(window_attributes)?;

        let (shared, surface) =
            shared_context.acquire(&window, gpu_resource_cache_limit, gpu_preference)?;
        let wayland = matches!(
            window.display_handle()?.as_raw(),
            RawDisplayHandle::Wayland(_)
        );

        // Initialize handles for partial cleanup.
        let mut driver = Self {
            shared,
            surface,
            swapchain: SwapchainKHR::null(),
            swapchain_images: Vec::new(),
            swapchain_extent: Extent2D::default(),
            swapchain_format: Format::UNDEFINED,
            transparent,
            wayland,
            image_available_semaphore: Semaphore::null(),
            render_finished_semaphores: Vec::new(),
            in_flight_fence: Fence::null(),
            gpu_cache_purged: false,
            frames: 0,
        };

        let create = |window: &Window| {
            create_swapchain(
                &driver.shared,
                surface,
                window.inner_size(),
                None,
                transparent,
                wayland,
            )
        };
        let parts = match create(&window) {
            Ok(parts) => parts,
            Err(error) => {
                super::probe::log_window_state(&window, "Vulkan swapchain creation failed");
                #[cfg(target_os = "windows")]
                super::probe::log_foreign_modules();
                if window.is_visible() != Some(false) {
                    return Err(error);
                }
                // Some Windows drivers refuse a swapchain for a window that was never shown.
                tracing::warn!("Retrying the Vulkan swapchain with the window shown: {error}");
                window.set_visible(true);
                match create(&window) {
                    Ok(parts) => {
                        tracing::info!("Vulkan swapchain created once the window was shown");
                        parts
                    }
                    Err(error) => {
                        super::probe::log_window_state(
                            &window,
                            "Vulkan swapchain creation failed with the window shown",
                        );
                        return Err(error);
                    }
                }
            }
        };
        driver.set_swapchain(parts);

        let (image_available_semaphore, in_flight_fence) =
            create_sync_objects(&driver.shared.device)?;
        driver.image_available_semaphore = image_available_semaphore;
        driver.in_flight_fence = in_flight_fence;
        driver
            .ensure_render_finished_semaphores()
            .map_err(vk_step("vkCreateSemaphore"))?;

        Ok((driver, window))
    }

    /// Return the GPU name.
    pub(crate) fn gpu_name(&self) -> &str {
        &self.shared.gpu_name
    }

    fn set_swapchain(&mut self, parts: SwapchainParts) {
        self.swapchain = parts.swapchain;
        self.swapchain_images = parts.images;
        self.swapchain_extent = parts.extent;
        self.swapchain_format = parts.format;
    }

    fn ensure_render_finished_semaphores(&mut self) -> Result<(), ash::vk::Result> {
        while self.render_finished_semaphores.len() < self.swapchain_images.len() {
            let semaphore = unsafe {
                self.shared
                    .device
                    .create_semaphore(&SemaphoreCreateInfo::default(), None)?
            };
            self.render_finished_semaphores.push(semaphore);
        }
        Ok(())
    }

    fn recreate_swapchain(&mut self, size: PhysicalSize<u32>) -> Result<(), DriverError> {
        unsafe {
            self.shared
                .device
                .device_wait_idle()
                .map_err(Self::vulkan_to_driver_error)?;
        }
        let old_swapchain = self.swapchain;
        let parts = create_swapchain(
            &self.shared,
            self.surface,
            size,
            Some(old_swapchain),
            self.transparent,
            self.wayland,
        )
        .map_err(|error| {
            tracing::error!("Failed to recreate Vulkan swapchain: {error}");
            DriverError::DeviceLost
        })?;
        self.set_swapchain(parts);
        unsafe {
            self.shared
                .swapchain_fns
                .destroy_swapchain(old_swapchain, None);
        }
        self.ensure_render_finished_semaphores()
            .map_err(Self::vulkan_to_driver_error)
    }

    pub fn present(
        &mut self,
        size: PhysicalSize<u32>,
        window: &Window,
        render: impl FnOnce(&mut SkiaSurface),
    ) -> Result<(), DriverError> {
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }

        unsafe {
            self.shared
                .device
                .wait_for_fences(&[self.in_flight_fence], true, u64::MAX)
                .map_err(Self::vulkan_to_driver_error)?;
        }

        let (image_index, suboptimal) = match unsafe {
            self.shared.swapchain_fns.acquire_next_image(
                self.swapchain,
                u64::MAX,
                self.image_available_semaphore,
                Fence::null(),
            )
        } {
            Ok(acquired) => acquired,
            Err(ash::vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                tracing::warn!(?size, "Vulkan swapchain out of date on acquire");
                self.recreate_swapchain(size)?;
                window.request_redraw();
                return Ok(());
            }
            Err(ash::vk::Result::ERROR_SURFACE_LOST_KHR) => {
                tracing::warn!(?size, "Vulkan surface lost on acquire");
                self.recreate_surface(window, size)?;
                window.request_redraw();
                return Ok(());
            }
            Err(error) => match Self::vulkan_to_driver_error(error) {
                DriverError::OutOfMemory if !self.gpu_cache_purged => {
                    tracing::warn!("Vulkan out of memory acquiring image, purging GPU cache");
                    self.shared.gr_context.borrow_mut().free_gpu_resources();
                    self.gpu_cache_purged = true;
                    window.request_redraw();
                    return Ok(());
                }
                driver_error => return Err(driver_error),
            },
        };

        self.gpu_cache_purged = false;

        let image = self.swapchain_images[image_index as usize];
        let (sk_format, color_type) = if self.swapchain_format == Format::R8G8B8A8_UNORM {
            (vk::Format::R8G8B8A8_UNORM, ColorType::RGBA8888)
        } else {
            (vk::Format::B8G8R8A8_UNORM, ColorType::BGRA8888)
        };

        let alloc = vk::Alloc::default();
        let sk_image_info = unsafe {
            vk::ImageInfo::new(
                image.as_raw() as _,
                alloc,
                vk::ImageTiling::OPTIMAL,
                vk::ImageLayout::UNDEFINED,
                sk_format,
                1,
                None,
                None,
                None,
                vk::SharingMode::EXCLUSIVE,
            )
        };
        let render_target = backend_render_targets::make_vk(
            (
                self.swapchain_extent.width as i32,
                self.swapchain_extent.height as i32,
            ),
            &sk_image_info,
        );

        let mut surface = wrap_render_target(
            &mut self.shared.gr_context.borrow_mut(),
            &render_target,
            SurfaceOrigin::TopLeft,
            color_type,
        )
        .ok_or(DriverError::DeviceLost)?;

        let image_available =
            unsafe { backend_semaphores::make_vk(self.image_available_semaphore.as_raw() as _) };
        if !surface.wait(&[image_available], false) {
            tracing::error!("Skia cannot wait on the Vulkan image-available semaphore");
            return Err(DriverError::DeviceLost);
        }

        render(&mut surface);
        self.frames += 1;
        super::probe::sample_frame("Vulkan", self.frames, &mut surface, window);

        window.pre_present_notify();

        let render_finished_semaphore = self.render_finished_semaphores[image_index as usize];
        let mut signal_semaphores =
            [unsafe { backend_semaphores::make_vk(render_finished_semaphore.as_raw() as _) }];
        let mut flush_info = FlushInfo::default();
        unsafe { flush_info.set_signal_semaphores(&mut signal_semaphores) };
        let present_state = vk::mutable_texture_states::new_vulkan(
            vk::ImageLayout::PRESENT_SRC_KHR,
            QUEUE_FAMILY_IGNORED,
        );

        let mut gr_context = self.shared.gr_context.borrow_mut();
        let semaphores_submitted = gr_context.flush_surface_with_texture_state(
            &mut surface,
            &flush_info,
            Some(&present_state),
        );
        let submitted = gr_context.submit(None);
        drop(gr_context);

        if semaphores_submitted != SemaphoresSubmitted::Yes || !submitted {
            tracing::error!(
                ?semaphores_submitted,
                submitted,
                "Skia failed to submit the Vulkan frame"
            );
            return Err(DriverError::DeviceLost);
        }

        unsafe {
            self.shared
                .device
                .reset_fences(&[self.in_flight_fence])
                .map_err(Self::vulkan_to_driver_error)?;

            self.shared
                .device
                .queue_submit(self.shared.queue, &[], self.in_flight_fence)
                .map_err(Self::vulkan_to_driver_error)?;
        };

        let wait_semaphores = [render_finished_semaphore];
        let swapchains = [self.swapchain];
        let image_indices = [image_index];
        let present_info = PresentInfoKHR::default()
            .wait_semaphores(&wait_semaphores)
            .swapchains(&swapchains)
            .image_indices(&image_indices);

        let result = unsafe {
            self.shared
                .swapchain_fns
                .queue_present(self.shared.queue, &present_info)
        };

        drop(surface);

        let present_suboptimal = match result {
            Ok(present_suboptimal) => present_suboptimal,
            Err(ash::vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                tracing::warn!(?size, "Vulkan swapchain out of date on present");
                self.recreate_swapchain(size)?;
                window.request_redraw();
                return Ok(());
            }
            Err(ash::vk::Result::ERROR_SURFACE_LOST_KHR) => {
                tracing::warn!(?size, "Vulkan surface lost on present");
                self.recreate_surface(window, size)?;
                window.request_redraw();
                return Ok(());
            }
            Err(error) => return Err(Self::vulkan_to_driver_error(error)),
        };

        if suboptimal || present_suboptimal {
            tracing::warn!(
                ?size,
                acquire = suboptimal,
                present = present_suboptimal,
                "Vulkan swapchain suboptimal"
            );
            self.recreate_swapchain(size)?;
        }

        Ok(())
    }

    /// Recreate the surface and its swapchain after the surface was lost.
    fn recreate_surface(
        &mut self,
        window: &Window,
        size: PhysicalSize<u32>,
    ) -> Result<(), DriverError> {
        unsafe {
            self.shared
                .device
                .device_wait_idle()
                .map_err(Self::vulkan_to_driver_error)?;
            self.shared
                .swapchain_fns
                .destroy_swapchain(self.swapchain, None);
            self.shared.surface_fns.destroy_surface(self.surface, None);
        }
        // Initialize handles for partial cleanup.
        self.swapchain = SwapchainKHR::null();
        self.surface = SurfaceKHR::null();

        self.surface = self.shared.create_surface(window).map_err(|error| {
            tracing::error!("Failed to recreate the Vulkan surface: {error}");
            DriverError::DeviceLost
        })?;

        self.recreate_swapchain(size)
    }

    pub fn resize(&mut self, size: PhysicalSize<u32>) -> Result<(), DriverError> {
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        tracing::debug!(?size, "Resizing Vulkan swapchain");
        self.recreate_swapchain(size)
    }

    /// Map Vulkan errors to driver errors.
    fn vulkan_to_driver_error(error: ash::vk::Result) -> DriverError {
        match error {
            ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
            | ash::vk::Result::ERROR_OUT_OF_HOST_MEMORY => DriverError::OutOfMemory,
            ash::vk::Result::ERROR_DEVICE_LOST => DriverError::DeviceLost,
            other => {
                tracing::error!("Unexpected Vulkan error, treating as device loss: {other:?}");
                DriverError::DeviceLost
            }
        }
    }
}

fn create_instance(
    entry: &Entry,
    extension_names: &[*const c_char],
    api_version: u32,
) -> Result<Instance, Box<dyn std::error::Error>> {
    let app_name = CString::new("AnyRender")?;
    let engine_name = CString::new("No Engine")?;
    let app_info = ApplicationInfo::default()
        .application_name(&app_name)
        .application_version(make_api_version(0, 1, 0, 0))
        .engine_name(&engine_name)
        .engine_version(make_api_version(0, 1, 0, 0))
        .api_version(api_version);

    let create_info = InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_extension_names(extension_names);

    unsafe { entry.create_instance(&create_info, None) }.map_err(vk_step("vkCreateInstance"))
}

fn pick_physical_device(
    instance: &Instance,
    surface_fns: &InstanceSurfaceFns,
    surface: SurfaceKHR,
    gpu_preference: GpuPreference,
    compositor_device: Option<DrmDevice>,
) -> Result<(PhysicalDevice, u32, String), Box<dyn std::error::Error>> {
    let prefer_discrete = gpu_preference == GpuPreference::Discrete;
    let devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(vk_step("vkEnumeratePhysicalDevices"))?;
    devices
        .into_iter()
        .filter_map(|physical_device| {
            let properties = unsafe { instance.get_physical_device_properties(physical_device) };
            let gpu_name = properties.device_name_as_c_str().unwrap_or(c"Unknown GPU");
            tracing::info!(
                gpu = ?gpu_name,
                device_type = ?properties.device_type,
                "Considering Vulkan GPU"
            );

            let rank = match properties.device_type {
                PhysicalDeviceType::INTEGRATED_GPU => if prefer_discrete { 1 } else { 0 },
                PhysicalDeviceType::DISCRETE_GPU => if prefer_discrete { 0 } else { 1 },
                PhysicalDeviceType::VIRTUAL_GPU => 2,
                PhysicalDeviceType::OTHER => 3,
                _ => return None,
            };
            let extensions =
                unsafe { instance.enumerate_device_extension_properties(physical_device) }.ok()?;
            let supports_extension = |name| {
                extensions.iter().any(|extension| {
                    (unsafe { CStr::from_ptr(extension.extension_name.as_ptr()) }) == name
                })
            };
            if !supports_extension(KHR_SWAPCHAIN_NAME) {
                tracing::info!(
                    gpu = ?gpu_name,
                    "Skipping Vulkan GPU without swapchain support"
                );
                return None;
            }

            if let Some(DrmDevice(major, minor)) = compositor_device {
                if !supports_extension(ash::vk::EXT_PHYSICAL_DEVICE_DRM_NAME) {
                    tracing::info!(
                        gpu = ?gpu_name,
                        "Skipping Vulkan GPU without DRM device properties"
                    );
                    return None;
                }

                let mut drm = ash::vk::PhysicalDeviceDrmPropertiesEXT::default();
                let mut properties = ash::vk::PhysicalDeviceProperties2::default().push_next(&mut drm);
                unsafe { instance.get_physical_device_properties2(physical_device, &mut properties) };

                let device = (i64::from(major), i64::from(minor));
                // Wayland may identify the same GPU by its primary (display/rendering) or render-only DRM node.
                let matches_primary = drm.has_primary != 0
                    && (drm.primary_major, drm.primary_minor) == device;
                let matches_render = drm.has_render != 0
                    && (drm.render_major, drm.render_minor) == device;
                if !matches_primary && !matches_render {
                    tracing::info!(
                        gpu = ?gpu_name,
                        "Skipping Vulkan GPU that does not match Wayland's preferred device"
                    );
                    return None;
                }
            }

            let queue_family_index = unsafe {
                instance
                    .get_physical_device_queue_family_properties(physical_device)
                    .iter()
                    .enumerate()
                    .find_map(|(index, props)| {
                        let supports_graphics = props.queue_flags.contains(QueueFlags::GRAPHICS);
                        let supports_surface = surface_fns
                            .get_physical_device_surface_support(
                                physical_device,
                                index as u32,
                                surface,
                            )
                            .unwrap_or(false);
                        (supports_graphics && supports_surface).then_some(index as u32)
                    })
            };
            let Some(queue_family_index) = queue_family_index else {
                tracing::info!(
                    gpu = ?gpu_name,
                    "Skipping Vulkan GPU without graphics presentation support"
                );
                return None;
            };

            Some((rank, physical_device, queue_family_index, properties))
        })
        .min_by_key(|(rank, ..)| *rank)
        .map(|(_, physical_device, queue_family_index, properties)| {
            let gpu_name = properties
                .device_name_as_c_str()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            tracing::info!(
                gpu = %gpu_name,
                device_type = ?properties.device_type,
                api_version = %format_api_version(properties.api_version),
                driver_version = format_args!("{:#x}", properties.driver_version),
                vendor_id = format_args!("{:#06x}", properties.vendor_id),
                device_id = format_args!("{:#06x}", properties.device_id),
                queue_family_index,
                "Selected Vulkan GPU"
            );
            (physical_device, queue_family_index, gpu_name)
        })
        .ok_or_else(|| "No suitable Vulkan physical device found, GPU-less software implementations are skipped".into())
}

fn create_logical_device(
    instance: &Instance,
    physical_device: PhysicalDevice,
    queue_family_index: u32,
) -> Result<(Device, Queue), Box<dyn std::error::Error>> {
    let queue_priorities = [1.0f32];
    let queue_create_info = DeviceQueueCreateInfo::default()
        .queue_family_index(queue_family_index)
        .queue_priorities(&queue_priorities);

    // Skia only uses sample rate shading when the device has it, so it is optional.
    let supported_features = unsafe { instance.get_physical_device_features(physical_device) };
    let has_optional_features = supported_features.sample_rate_shading != 0;
    let features = PhysicalDeviceFeatures::default().sample_rate_shading(has_optional_features);

    let extensions = DEVICE_EXTENSIONS
        .iter()
        .map(|extension| extension.as_ptr())
        .collect::<Vec<_>>();

    let create_device = |features: &PhysicalDeviceFeatures| {
        let create_info = DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_create_info))
            .enabled_extension_names(&extensions)
            .enabled_features(features);
        unsafe { instance.create_device(physical_device, &create_info, None) }
    };

    let device = match create_device(&features) {
        Ok(device) => device,
        // Some drivers fail device creation on optional features they report as supported.
        Err(error) if has_optional_features => {
            tracing::warn!(
                ?error,
                "vkCreateDevice failed with optional features, retrying without them"
            );
            create_device(&PhysicalDeviceFeatures::default()).map_err(vk_step("vkCreateDevice"))?
        }
        Err(error) => return Err(vk_step("vkCreateDevice")(error)),
    };

    let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

    Ok((device, queue))
}

/// Swapchain handles and the parameters it was created with.
struct SwapchainParts {
    swapchain: SwapchainKHR,
    images: Vec<Image>,
    extent: Extent2D,
    format: Format,
}

/// Usage Skia requires to wrap a swapchain image as a render target.
const SWAPCHAIN_IMAGE_USAGE: ImageUsageFlags = ImageUsageFlags::from_raw(
    ImageUsageFlags::COLOR_ATTACHMENT.as_raw()
        | ImageUsageFlags::TRANSFER_SRC.as_raw()
        | ImageUsageFlags::TRANSFER_DST.as_raw(),
);

/// Swapchain formats Skia can render into, in order of preference.
const SWAPCHAIN_FORMATS: &[Format] = &[Format::B8G8R8A8_UNORM, Format::R8G8B8A8_UNORM];

fn pick_surface_format(
    surface_formats: &[SurfaceFormatKHR],
) -> Result<SurfaceFormatKHR, Box<dyn std::error::Error>> {
    // A single UNDEFINED entry means the surface accepts any format.
    if let [only] = surface_formats
        && only.format == Format::UNDEFINED
    {
        return Ok(SurfaceFormatKHR {
            format: Format::B8G8R8A8_UNORM,
            color_space: ColorSpaceKHR::SRGB_NONLINEAR,
        });
    }

    SWAPCHAIN_FORMATS
        .iter()
        .find_map(|wanted| {
            surface_formats.iter().copied().find(|surface_format| {
                surface_format.format == *wanted
                    && surface_format.color_space == ColorSpaceKHR::SRGB_NONLINEAR
            })
        })
        .ok_or_else(|| {
            format!(
                "No supported 8-bit sRGB Vulkan surface format, surface offers {surface_formats:?}"
            )
            .into()
        })
}

fn pick_composite_alpha(
    supported: CompositeAlphaFlagsKHR,
    transparent: bool,
) -> Result<CompositeAlphaFlagsKHR, Box<dyn std::error::Error>> {
    let candidates: &[CompositeAlphaFlagsKHR] = if transparent {
        &[
            CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            CompositeAlphaFlagsKHR::POST_MULTIPLIED,
            CompositeAlphaFlagsKHR::INHERIT,
        ]
    } else {
        &[
            CompositeAlphaFlagsKHR::OPAQUE,
            CompositeAlphaFlagsKHR::INHERIT,
            CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        ]
    };
    candidates
        .iter()
        .copied()
        .find(|mode| supported.contains(*mode))
        .ok_or_else(|| {
            format!(
                "Vulkan surface supports no usable composite alpha mode (transparent: {transparent}, supported: {supported:?})"
            )
            .into()
        })
}

fn create_swapchain(
    shared: &VulkanInner,
    surface: SurfaceKHR,
    size: PhysicalSize<u32>,
    old_swapchain: Option<SwapchainKHR>,
    transparent: bool,
    wayland: bool,
) -> Result<SwapchainParts, Box<dyn std::error::Error>> {
    let surface_caps = unsafe {
        shared
            .surface_fns
            .get_physical_device_surface_capabilities(shared.physical_device, surface)
    }
    .map_err(vk_step("vkGetPhysicalDeviceSurfaceCapabilitiesKHR"))?;

    let surface_formats = unsafe {
        shared
            .surface_fns
            .get_physical_device_surface_formats(shared.physical_device, surface)
    }
    .map_err(vk_step("vkGetPhysicalDeviceSurfaceFormatsKHR"))?;
    let format = pick_surface_format(&surface_formats)?;

    // Use MAILBOX on Wayland when available.
    let present_modes = unsafe {
        shared
            .surface_fns
            .get_physical_device_surface_present_modes(shared.physical_device, surface)
    }
    .map_err(vk_step("vkGetPhysicalDeviceSurfacePresentModesKHR"))?;
    let present_mode = if wayland && present_modes.contains(&PresentModeKHR::MAILBOX) {
        PresentModeKHR::MAILBOX
    } else {
        PresentModeKHR::FIFO
    };

    let extent = if surface_caps.current_extent.width == u32::MAX {
        Extent2D {
            width: size
                .width
                .max(surface_caps.min_image_extent.width)
                .min(surface_caps.max_image_extent.width),
            height: size
                .height
                .max(surface_caps.min_image_extent.height)
                .min(surface_caps.max_image_extent.height),
        }
    } else {
        surface_caps.current_extent
    };
    if extent.width == 0 || extent.height == 0 {
        return Err(format!(
            "Vulkan surface has a zero-sized extent {}x{}, the window may be minimized",
            extent.width, extent.height
        )
        .into());
    }

    // Use three images for MAILBOX.
    let wanted_image_count = if present_mode == PresentModeKHR::MAILBOX {
        3
    } else {
        2
    };
    let mut image_count = surface_caps.min_image_count.max(wanted_image_count);
    if surface_caps.max_image_count > 0 {
        image_count = image_count.min(surface_caps.max_image_count);
    }

    let composite_alpha =
        pick_composite_alpha(surface_caps.supported_composite_alpha, transparent)?;

    let image_usage = SWAPCHAIN_IMAGE_USAGE;
    if !surface_caps.supported_usage_flags.contains(image_usage) {
        return Err(format!(
            "Vulkan surface images do not support {image_usage:?}, supported usage: {:?}",
            surface_caps.supported_usage_flags
        )
        .into());
    }
    let image_limits = unsafe {
        shared.instance.get_physical_device_image_format_properties(
            shared.physical_device,
            format.format,
            ImageType::TYPE_2D,
            ImageTiling::OPTIMAL,
            image_usage,
            ImageCreateFlags::empty(),
        )
    }
    .map_err(|error| {
        format!(
            "Vulkan cannot create {:?} images with {image_usage:?}: {error:?}",
            format.format
        )
    })?;
    if extent.width > image_limits.max_extent.width
        || extent.height > image_limits.max_extent.height
    {
        return Err(format!(
            "Vulkan swapchain extent {}x{} exceeds the {:?} image limit {:?}",
            extent.width, extent.height, format.format, image_limits.max_extent
        )
        .into());
    }

    let pre_transform = if surface_caps
        .supported_transforms
        .contains(surface_caps.current_transform)
    {
        surface_caps.current_transform
    } else {
        SurfaceTransformFlagsKHR::IDENTITY
    };

    let create_info = SwapchainCreateInfoKHR::default()
        .surface(surface)
        .min_image_count(image_count)
        .image_format(format.format)
        .image_color_space(format.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(image_usage)
        .image_sharing_mode(SharingMode::EXCLUSIVE)
        .pre_transform(pre_transform)
        .composite_alpha(composite_alpha)
        .present_mode(present_mode)
        .clipped(true)
        .old_swapchain(old_swapchain.unwrap_or(SwapchainKHR::null()));

    tracing::info!(
        ?present_modes,
        ?present_mode,
        image_count,
        min_image_count = surface_caps.min_image_count,
        max_image_count = surface_caps.max_image_count,
        ?extent,
        ?format,
        ?image_usage,
        ?composite_alpha,
        supported_composite_alpha = ?surface_caps.supported_composite_alpha,
        ?pre_transform,
        "Creating Vulkan swapchain"
    );

    let swapchain = match unsafe { shared.swapchain_fns.create_swapchain(&create_info, None) } {
        Ok(swapchain) => swapchain,
        Err(error) => {
            let layers = unsafe { shared.entry.enumerate_instance_layer_properties() }
                .unwrap_or_default()
                .iter()
                .filter_map(|layer| layer.layer_name_as_c_str().ok())
                .map(|name| name.to_string_lossy().into_owned())
                .collect::<Vec<_>>();
            tracing::warn!(
                ?error,
                current_extent = ?surface_caps.current_extent,
                min_image_extent = ?surface_caps.min_image_extent,
                max_image_extent = ?surface_caps.max_image_extent,
                supported_usage = ?surface_caps.supported_usage_flags,
                supported_transforms = ?surface_caps.supported_transforms,
                current_transform = ?surface_caps.current_transform,
                max_image_array_layers = surface_caps.max_image_array_layers,
                ?surface_formats,
                ?layers,
                "Vulkan swapchain creation failed"
            );
            return Err(vk_step("vkCreateSwapchainKHR")(error));
        }
    };
    let images = match unsafe { shared.swapchain_fns.get_swapchain_images(swapchain) } {
        Ok(images) => images,
        Err(error) => {
            unsafe { shared.swapchain_fns.destroy_swapchain(swapchain, None) };
            return Err(vk_step("vkGetSwapchainImagesKHR")(error));
        }
    };

    Ok(SwapchainParts {
        swapchain,
        images,
        extent,
        format: format.format,
    })
}

#[allow(clippy::too_many_arguments)]
fn create_gr_context(
    entry: &Entry,
    instance: &Instance,
    physical_device: PhysicalDevice,
    device: &Device,
    queue: Queue,
    queue_family_index: u32,
    gpu_resource_cache_limit: usize,
    instance_extensions: &[*const c_char],
    api_version: u32,
) -> Result<DirectContext, Box<dyn std::error::Error>> {
    let get_proc = unsafe {
        |gpo: vk::GetProcOf| {
            let get_device_proc_addr = instance.fp_v1_0().get_device_proc_addr;

            match gpo {
                vk::GetProcOf::Instance(instance, name) => {
                    let vk_instance = ash::vk::Instance::from_raw(instance as _);
                    entry.get_instance_proc_addr(vk_instance, name)
                }
                vk::GetProcOf::Device(device, name) => {
                    let vk_device = ash::vk::Device::from_raw(device as _);
                    get_device_proc_addr(vk_device, name)
                }
            }
            .map(|f| f as _)
            .unwrap_or(ptr::null())
        }
    };

    let instance_extensions = instance_extensions
        .iter()
        .filter_map(|name| unsafe { CStr::from_ptr(*name) }.to_str().ok())
        .collect::<Vec<_>>();
    let device_extensions = DEVICE_EXTENSIONS
        .iter()
        .filter_map(|extension| extension.to_str().ok())
        .collect::<Vec<_>>();

    let max_api_version = vk::Version::new(
        api_version_major(api_version) as usize,
        api_version_minor(api_version) as usize,
        api_version_patch(api_version) as usize,
    );

    let backend_context = unsafe {
        vk::BackendContext::new_builder(
            instance.handle().as_raw() as _,
            physical_device.as_raw() as _,
            device.handle().as_raw() as _,
            (queue.as_raw() as _, queue_family_index as usize),
            &get_proc,
            Some(max_api_version),
        )
        .with_extensions(&instance_extensions, &device_extensions)
        .build()
    };

    let context_options = ContextOptions::default();

    let mut gr_context = direct_contexts::make_vulkan(&backend_context, &context_options)
        .ok_or("Failed to create Vulkan Skia context")?;

    gr_context.set_resource_cache_limit(gpu_resource_cache_limit);

    Ok(gr_context)
}

fn format_api_version(version: u32) -> String {
    format!(
        "{}.{}.{}",
        api_version_major(version),
        api_version_minor(version),
        api_version_patch(version)
    )
}

fn create_sync_objects(device: &Device) -> Result<(Semaphore, Fence), Box<dyn std::error::Error>> {
    let semaphore_info = SemaphoreCreateInfo::default();
    let fence_info = FenceCreateInfo::default().flags(FenceCreateFlags::SIGNALED);

    let image_available_semaphore = unsafe { device.create_semaphore(&semaphore_info, None) }
        .map_err(vk_step("vkCreateSemaphore"))?;
    let in_flight_fence = match unsafe { device.create_fence(&fence_info, None) } {
        Ok(fence) => fence,
        Err(error) => {
            unsafe { device.destroy_semaphore(image_available_semaphore, None) };
            return Err(vk_step("vkCreateFence")(error));
        }
    };

    Ok((image_available_semaphore, in_flight_fence))
}
