//! Logs what reached the screen on the first frames, so a window that comes up blank or black
//! on some drivers says whether Skia drew nothing or the driver/compositor dropped the frame.

use freya_engine::prelude::{
    AlphaType,
    ColorType,
    IPoint,
    ImageInfo,
    Surface as SkiaSurface,
};
use winit::window::Window;

pub(crate) const SAMPLED_FRAMES: [u64; 3] = [1, 10, 120];
const SAMPLED_ROWS: i32 = 9;
/// Fills the readback buffer so pixels the GPU never wrote are told apart from black.
const UNTOUCHED: [u8; 4] = [0xA5; 4];

pub(crate) struct FrameSample {
    /// Every sampled pixel read back as 0,0,0,0 or was never written, so not even the
    /// background clear reached the framebuffer.
    pub(crate) nothing_drawn: bool,
}

/// Read a few rows of the frame back from the GPU and log how much of it is not black.
pub(crate) fn sample_frame(
    driver: &'static str,
    frame: u64,
    surface: &mut SkiaSurface,
    window: &Window,
) -> Option<FrameSample> {
    if !SAMPLED_FRAMES.contains(&frame) {
        return None;
    }
    let (width, height) = (surface.width(), surface.height());
    if width <= 0 || height <= 0 {
        return None;
    }

    let info = ImageInfo::new((width, 1), ColorType::RGBA8888, AlphaType::Unpremul, None);
    let row_bytes = width as usize * 4;
    let mut row = vec![0u8; row_bytes];
    let (mut sampled, mut non_black, mut failed_rows) = (0u64, 0u64, 0u32);
    let (mut untouched, mut transparent_black) = (0u64, 0u64);
    let mut sum = [0u64; 4];
    for index in 0..SAMPLED_ROWS {
        let y = height * (2 * index + 1) / (2 * SAMPLED_ROWS);
        row.as_chunks_mut::<4>().0.fill(UNTOUCHED);
        if !surface.read_pixels(&info, &mut row, row_bytes, IPoint::new(0, y)) {
            failed_rows += 1;
            continue;
        }
        for pixel in row.as_chunks::<4>().0 {
            sampled += 1;
            if *pixel == UNTOUCHED {
                untouched += 1;
                continue;
            }
            if *pixel == [0, 0, 0, 0] {
                transparent_black += 1;
            }
            if pixel[..3] != [0, 0, 0] {
                non_black += 1;
            }
            for (total, channel) in sum.iter_mut().zip(pixel) {
                *total += u64::from(*channel);
            }
        }
    }
    let mean_rgba = sum.map(|total| total.checked_div(sampled).unwrap_or(0));
    let non_black_percent = if sampled == 0 {
        0.0
    } else {
        non_black as f64 * 100.0 / sampled as f64
    };

    tracing::info!(
        driver,
        frame,
        width,
        height,
        sampled,
        failed_rows,
        untouched,
        transparent_black,
        non_black_percent = format!("{non_black_percent:.1}"),
        ?mean_rgba,
        "Frame content sample"
    );
    log_window_state(window, "frame sample");

    #[cfg(target_os = "windows")]
    if sampled > 0 && non_black == 0 && frame == SAMPLED_FRAMES[SAMPLED_FRAMES.len() - 1] {
        log_foreign_modules();
    }

    Some(FrameSample {
        nothing_drawn: sampled > 0 && untouched + transparent_black == sampled,
    })
}

/// Log the window and monitor geometry, plus the Win32 styles and DWM state on Windows.
pub(crate) fn log_window_state(window: &Window, context: &'static str) {
    let monitor = window.current_monitor();
    tracing::info!(
        context,
        visible = ?window.is_visible(),
        maximized = window.is_maximized(),
        minimized = ?window.is_minimized(),
        decorated = window.is_decorated(),
        inner_size = ?window.inner_size(),
        outer_size = ?window.outer_size(),
        outer_position = ?window.outer_position().ok(),
        scale_factor = window.scale_factor(),
        monitor = ?monitor.as_ref().and_then(|monitor| monitor.name()),
        monitor_size = ?monitor.as_ref().map(|monitor| monitor.size()),
        monitor_position = ?monitor.as_ref().map(|monitor| monitor.position()),
        monitor_refresh_millihertz = ?monitor.as_ref().and_then(|monitor| monitor.refresh_rate_millihertz()),
        "Window state"
    );

    #[cfg(target_os = "windows")]
    win32::log_state(window, context);
}

/// Log every DLL loaded from outside the Windows directory: overlays, capture hooks and
/// injected tools that sit between the app and the GPU driver.
#[cfg(target_os = "windows")]
pub(crate) fn log_foreign_modules() {
    win32::log_foreign_modules();
}

#[cfg(target_os = "windows")]
mod win32 {
    use std::{
        ffi::c_void,
        mem,
    };

    use raw_window_handle::{
        HasWindowHandle,
        RawWindowHandle,
    };
    use windows_sys::Win32::{
        Foundation::{
            CloseHandle,
            HWND,
            INVALID_HANDLE_VALUE,
        },
        Graphics::Dwm::{
            DWMWA_CLOAKED,
            DWMWA_EXTENDED_FRAME_BOUNDS,
            DwmGetWindowAttribute,
        },
        System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot,
            MODULEENTRY32W,
            Module32FirstW,
            Module32NextW,
            TH32CS_SNAPMODULE,
        },
        UI::WindowsAndMessaging::{
            GWL_EXSTYLE,
            GWL_STYLE,
            GetWindowLongW,
            IsIconic,
            IsWindowVisible,
        },
    };
    use winit::window::Window;

    fn hwnd(window: &Window) -> Option<HWND> {
        match window.window_handle().ok()?.as_raw() {
            RawWindowHandle::Win32(handle) => Some(handle.hwnd.get() as HWND),
            _ => None,
        }
    }

    pub(super) fn log_state(window: &Window, context: &'static str) {
        let Some(hwnd) = hwnd(window) else {
            return;
        };

        let style = unsafe { GetWindowLongW(hwnd, GWL_STYLE) } as u32;
        let ex_style = unsafe { GetWindowLongW(hwnd, GWL_EXSTYLE) } as u32;
        let mut cloaked = 0u32;
        let cloaked_result = unsafe {
            DwmGetWindowAttribute(
                hwnd,
                DWMWA_CLOAKED as _,
                (&raw mut cloaked).cast::<c_void>(),
                mem::size_of::<u32>() as u32,
            )
        };
        let mut frame = [0i32; 4];
        let frame_result = unsafe {
            DwmGetWindowAttribute(
                hwnd,
                DWMWA_EXTENDED_FRAME_BOUNDS as _,
                frame.as_mut_ptr().cast::<c_void>(),
                mem::size_of_val(&frame) as u32,
            )
        };

        tracing::info!(
            context,
            style = format!("{style:#010x}"),
            ex_style = format!("{ex_style:#010x}"),
            is_window_visible = unsafe { IsWindowVisible(hwnd) } != 0,
            iconic = unsafe { IsIconic(hwnd) } != 0,
            cloaked = (cloaked_result == 0).then_some(cloaked),
            dwm_frame_ltrb = ?(frame_result == 0).then_some(frame),
            "Win32 window state"
        );
    }

    pub(super) fn log_foreign_modules() {
        let system_root = std::env::var("SystemRoot")
            .unwrap_or_else(|_| r"C:\Windows".into())
            .to_lowercase();
        let exe = std::env::current_exe()
            .map(|path| path.to_string_lossy().to_lowercase())
            .unwrap_or_default();

        let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, 0) };
        if snapshot == INVALID_HANDLE_VALUE {
            tracing::warn!("Could not list the loaded modules");
            return;
        }

        let mut modules = Vec::new();
        let mut entry: MODULEENTRY32W = unsafe { mem::zeroed() };
        entry.dwSize = mem::size_of::<MODULEENTRY32W>() as u32;
        let mut more = unsafe { Module32FirstW(snapshot, &mut entry) } != 0;
        while more {
            let len = entry
                .szExePath
                .iter()
                .position(|c| *c == 0)
                .unwrap_or(entry.szExePath.len());
            let path = String::from_utf16_lossy(&entry.szExePath[..len]);
            let lower = path.to_lowercase();
            if !lower.starts_with(&system_root) && lower != exe {
                modules.push(path);
            }
            more = unsafe { Module32NextW(snapshot, &mut entry) } != 0;
        }
        unsafe { CloseHandle(snapshot) };

        tracing::info!(?modules, "Loaded modules outside the Windows directory");
    }
}
