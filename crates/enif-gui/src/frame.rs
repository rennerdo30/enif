//! Modern Windows 11 borderless frame with native caption behavior.
//!
//! Content extends seamlessly into the title bar while retaining native Windows 11:
//! - rounded corners, themed frame border/caption colors, drop shadow (`DwmSetWindowAttribute`)
//! - edge resize handles (`HTTOP`, `HTTOPLEFT`, `HTTOPRIGHT`; side/bottom via DWM borders)
//! - Aero Snap drag, double-click to maximize/restore and the system menu on empty titlebar space
//! - the Snap Layouts flyout on hover over the maximize button (`HTMAXBUTTON`)
//!
//! Non-Windows platforms keep their native decorations; all functions become no-ops.

/// Titlebar geometry in physical pixels, published every frame by the UI.
#[cfg_attr(not(windows), allow(dead_code))]
pub struct CaptionGeometry {
    /// Height of the draggable caption band.
    pub height: f32,
    /// Horizontal spans inside the caption band that host interactive controls.
    pub interactive_spans: Vec<(f32, f32)>,
    /// Left edge of the caption button strip.
    pub buttons_left: f32,
    /// Horizontal span of the maximize button (reported as `HTMAXBUTTON`).
    pub max_button: (f32, f32),
}

#[cfg(windows)]
mod win {
    use std::sync::atomic::{AtomicBool, AtomicI32, AtomicIsize, Ordering};
    use std::sync::{Mutex, OnceLock};

    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
    use windows_sys::Win32::Graphics::Dwm::{
        DWMWA_BORDER_COLOR, DWMWA_CAPTION_COLOR, DWMWA_USE_IMMERSIVE_DARK_MODE,
        DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND, DwmSetWindowAttribute,
    };
    use windows_sys::Win32::Graphics::Gdi::ScreenToClient;
    use windows_sys::Win32::UI::HiDpi::{GetDpiForWindow, GetSystemMetricsForDpi};
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        TME_LEAVE, TME_NONCLIENT, TRACKMOUSEEVENT, TrackMouseEvent,
    };
    use windows_sys::Win32::UI::Shell::{DefSubclassProc, SetWindowSubclass};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetClientRect, HTCAPTION, HTCLIENT, HTMAXBUTTON, HTTOP, HTTOPLEFT, HTTOPRIGHT, IsZoomed,
        NCCALCSIZE_PARAMS, SM_CXPADDEDBORDER, SM_CYFRAME, SW_MAXIMIZE, SW_RESTORE,
        SWP_FRAMECHANGED, SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER, SetWindowPos, ShowWindow,
        WM_NCCALCSIZE, WM_NCHITTEST, WM_NCLBUTTONDBLCLK, WM_NCLBUTTONDOWN, WM_NCLBUTTONUP,
        WM_NCMOUSELEAVE, WM_NCMOUSEMOVE,
    };

    use super::CaptionGeometry;

    /// Subclass id for `SetWindowSubclass`.
    const SUBCLASS_ID: usize = 1;
    /// Frame colors in COLORREF (0x00BBGGRR), matching the active palette's chrome + hairline.
    const DARK_BORDER: u32 = 0x002F_2825;
    const DARK_CAPTION: u32 = 0x000F_0C0B;
    const LIGHT_BORDER: u32 = 0x00D5_CDC8;
    const LIGHT_CAPTION: u32 = 0x00F3_F0EE;

    static HWND_RAW: AtomicIsize = AtomicIsize::new(0);
    static CAPTION_HEIGHT: AtomicI32 = AtomicI32::new(0);
    static BUTTONS_LEFT: AtomicI32 = AtomicI32::new(i32::MAX);
    static MAX_LEFT: AtomicI32 = AtomicI32::new(0);
    static MAX_RIGHT: AtomicI32 = AtomicI32::new(0);
    static INTERACTIVE_SPANS: OnceLock<Mutex<Vec<(i32, i32)>>> = OnceLock::new();

    static MAX_HOVERED: AtomicBool = AtomicBool::new(false);
    static MAX_PRESSED: AtomicBool = AtomicBool::new(false);
    static INSTALLED: AtomicBool = AtomicBool::new(false);
    static REPAINT: OnceLock<Box<dyn Fn() + Send + Sync>> = OnceLock::new();

    pub fn is_custom_frame_active() -> bool {
        INSTALLED.load(Ordering::Relaxed)
    }

    pub fn set_caption(c: &CaptionGeometry) {
        let s = |a: &AtomicI32, v: f32| a.store(v.round() as i32, Ordering::Relaxed);
        s(&CAPTION_HEIGHT, c.height);
        s(&BUTTONS_LEFT, c.buttons_left);
        s(&MAX_LEFT, c.max_button.0);
        s(&MAX_RIGHT, c.max_button.1);

        let spans = INTERACTIVE_SPANS.get_or_init(|| Mutex::new(Vec::new()));
        if let Ok(mut guard) = spans.lock() {
            guard.clear();
            guard.extend(
                c.interactive_spans
                    .iter()
                    .map(|&(l, r)| (l.floor() as i32, r.ceil() as i32)),
            );
        }
    }

    pub fn max_button_state() -> (bool, bool) {
        (
            MAX_HOVERED.load(Ordering::Relaxed),
            MAX_PRESSED.load(Ordering::Relaxed),
        )
    }

    fn hwnd_of(window: &impl raw_window_handle::HasWindowHandle) -> Option<HWND> {
        match window.window_handle().ok()?.as_raw() {
            raw_window_handle::RawWindowHandle::Win32(h) => Some(h.hwnd.get() as HWND),
            _ => None,
        }
    }

    unsafe fn set_attr_u32(hwnd: HWND, attr: i32, value: u32) {
        unsafe {
            DwmSetWindowAttribute(
                hwnd,
                attr as _,
                (&raw const value).cast(),
                std::mem::size_of::<u32>() as u32,
            );
        }
    }

    /// Applies dark or light DWM frame attributes (border, caption, immersive dark mode).
    pub fn set_dark(dark: bool) {
        let raw = HWND_RAW.load(Ordering::Relaxed);
        if raw == 0 {
            return;
        }
        let hwnd = raw as HWND;
        let (border, caption) = if dark {
            (DARK_BORDER, DARK_CAPTION)
        } else {
            (LIGHT_BORDER, LIGHT_CAPTION)
        };
        unsafe {
            set_attr_u32(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, u32::from(dark));
            set_attr_u32(hwnd, DWMWA_BORDER_COLOR, border);
            set_attr_u32(hwnd, DWMWA_CAPTION_COLOR, caption);
        }
    }

    pub fn install(
        window: &impl raw_window_handle::HasWindowHandle,
        dark: bool,
        repaint: impl Fn() + Send + Sync + 'static,
    ) -> bool {
        let Some(hwnd) = hwnd_of(window) else {
            return false;
        };
        let _ = REPAINT.set(Box::new(repaint));
        HWND_RAW.store(hwnd as isize, Ordering::Relaxed);

        unsafe {
            set_attr_u32(hwnd, DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND as u32);
        }
        set_dark(dark);
        unsafe {
            SetWindowSubclass(hwnd, Some(subclass_proc), SUBCLASS_ID, 0);
            SetWindowPos(
                hwnd,
                std::ptr::null_mut(),
                0,
                0,
                0,
                0,
                SWP_FRAMECHANGED | SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER,
            );
        }
        INSTALLED.store(true, Ordering::Relaxed);
        true
    }

    fn trigger_repaint() {
        if let Some(f) = REPAINT.get() {
            f();
        }
    }

    fn set_flag(flag: &AtomicBool, value: bool) {
        if flag.swap(value, Ordering::Relaxed) != value {
            trigger_repaint();
        }
    }

    unsafe fn frame_thickness(hwnd: HWND) -> i32 {
        unsafe {
            let dpi = GetDpiForWindow(hwnd);
            GetSystemMetricsForDpi(SM_CYFRAME, dpi) + GetSystemMetricsForDpi(SM_CXPADDEDBORDER, dpi)
        }
    }

    fn caption_hit(x: i32, y: i32) -> u32 {
        if y >= CAPTION_HEIGHT.load(Ordering::Relaxed) {
            return HTCLIENT;
        }
        if x >= BUTTONS_LEFT.load(Ordering::Relaxed) {
            let (l, r) = (
                MAX_LEFT.load(Ordering::Relaxed),
                MAX_RIGHT.load(Ordering::Relaxed),
            );
            return if x >= l && x < r {
                HTMAXBUTTON
            } else {
                HTCLIENT
            };
        }
        if let Some(lock) = INTERACTIVE_SPANS.get()
            && let Ok(spans) = lock.lock()
            && spans.iter().any(|&(l, r)| x >= l && x < r)
        {
            return HTCLIENT;
        }
        HTCAPTION
    }

    unsafe extern "system" fn subclass_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
        _id: usize,
        _data: usize,
    ) -> LRESULT {
        unsafe {
            match msg {
                // Extend the client area over the system caption; keep the side/bottom resize
                // borders that DWM paints invisibly. When maximized, inset the top so content
                // is not pushed off-screen.
                WM_NCCALCSIZE if wparam != 0 => {
                    let params = lparam as *mut NCCALCSIZE_PARAMS;
                    let original_top = (*params).rgrc[0].top;
                    let r = DefSubclassProc(hwnd, msg, wparam, lparam);
                    if r != 0 {
                        return r;
                    }
                    let rect: &mut RECT = &mut (*params).rgrc[0];
                    rect.top = original_top;
                    if IsZoomed(hwnd) != 0 {
                        rect.top += frame_thickness(hwnd);
                    }
                    0
                }
                WM_NCHITTEST => {
                    let hit = DefSubclassProc(hwnd, msg, wparam, lparam);
                    if hit != HTCLIENT as LRESULT {
                        return hit;
                    }
                    let mut pt = POINT {
                        x: (lparam & 0xFFFF) as i16 as i32,
                        y: ((lparam >> 16) & 0xFFFF) as i16 as i32,
                    };
                    ScreenToClient(hwnd, &mut pt);
                    let border = frame_thickness(hwnd);
                    if IsZoomed(hwnd) == 0 && pt.y < border {
                        let mut rc = RECT::default();
                        GetClientRect(hwnd, &mut rc);
                        return if pt.x < border * 2 {
                            HTTOPLEFT as LRESULT
                        } else if pt.x > rc.right - border * 2 {
                            HTTOPRIGHT as LRESULT
                        } else {
                            HTTOP as LRESULT
                        };
                    }
                    caption_hit(pt.x, pt.y) as LRESULT
                }
                WM_NCMOUSEMOVE => {
                    let over = wparam == HTMAXBUTTON as WPARAM;
                    if over && !MAX_HOVERED.load(Ordering::Relaxed) {
                        let mut tme = TRACKMOUSEEVENT {
                            cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32,
                            dwFlags: TME_LEAVE | TME_NONCLIENT,
                            hwndTrack: hwnd,
                            dwHoverTime: 0,
                        };
                        TrackMouseEvent(&mut tme);
                    }
                    set_flag(&MAX_HOVERED, over);
                    if !over {
                        set_flag(&MAX_PRESSED, false);
                    }
                    DefSubclassProc(hwnd, msg, wparam, lparam)
                }
                WM_NCMOUSELEAVE => {
                    set_flag(&MAX_HOVERED, false);
                    set_flag(&MAX_PRESSED, false);
                    DefSubclassProc(hwnd, msg, wparam, lparam)
                }
                // Swallow the classic max-button press so DWM doesn't paint legacy chrome;
                // keep the pressed visual for our painted button.
                WM_NCLBUTTONDOWN | WM_NCLBUTTONDBLCLK if wparam == HTMAXBUTTON as WPARAM => {
                    set_flag(&MAX_PRESSED, true);
                    0
                }
                WM_NCLBUTTONUP if wparam == HTMAXBUTTON as WPARAM => {
                    if MAX_PRESSED.swap(false, Ordering::Relaxed) {
                        let cmd = if IsZoomed(hwnd) != 0 {
                            SW_RESTORE
                        } else {
                            SW_MAXIMIZE
                        };
                        ShowWindow(hwnd, cmd);
                    }
                    trigger_repaint();
                    0
                }
                _ => DefSubclassProc(hwnd, msg, wparam, lparam),
            }
        }
    }
}

#[cfg(not(windows))]
mod win {
    use super::CaptionGeometry;

    pub fn is_custom_frame_active() -> bool {
        false
    }

    pub fn set_caption(_c: &CaptionGeometry) {}

    pub fn set_dark(_dark: bool) {}

    pub fn max_button_state() -> (bool, bool) {
        (false, false)
    }

    pub fn install(
        _window: &impl raw_window_handle::HasWindowHandle,
        _dark: bool,
        _repaint: impl Fn() + Send + Sync + 'static,
    ) -> bool {
        false
    }
}

pub use win::{install, is_custom_frame_active, max_button_state, set_caption, set_dark};
