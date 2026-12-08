//! Modern Windows 11 borderless frame with native caption behavior.
//!
//! Content extends seamlessly into the title bar while retaining native Windows 11:
//! - rounded corners, dark frame border, and drop shadow (`DwmSetWindowAttribute`)
//! - edge resize handles (`HTTOP`, `HTTOPLEFT`, `HTTOPRIGHT`, side/bottom DWM borders)
//! - Aero Snap drag and double-click to maximize/restore on empty titlebar space
//! - Windows 11 Snap Layouts flyout on hover over the maximize button (`HTMAXBUTTON`)

#[cfg(windows)]
mod win {
    use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
    use std::sync::{Mutex, OnceLock};

    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
    use windows_sys::Win32::Graphics::Dwm::DwmSetWindowAttribute;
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

    const DWMWA_USE_IMMERSIVE_DARK_MODE: u32 = 20;
    const DWMWA_WINDOW_CORNER_PREFERENCE: u32 = 33;
    const DWMWA_BORDER_COLOR: u32 = 34;
    const DWMWCP_ROUND: u32 = 2;

    static CAPTION_HEIGHT: AtomicI32 = AtomicI32::new(0);
    static BUTTONS_LEFT: AtomicI32 = AtomicI32::new(i32::MAX);
    static MAX_LEFT: AtomicI32 = AtomicI32::new(0);
    static MAX_RIGHT: AtomicI32 = AtomicI32::new(0);
    static INTERACTIVE_SPANS: OnceLock<Mutex<Vec<(i32, i32)>>> = OnceLock::new();

    static MAX_HOVERED: AtomicBool = AtomicBool::new(false);
    static MAX_PRESSED: AtomicBool = AtomicBool::new(false);
    static INSTALLED: AtomicBool = AtomicBool::new(false);
    static REPAINT: OnceLock<Box<dyn Fn() + Send + Sync>> = OnceLock::new();

    pub struct CaptionGeometry {
        pub height: f32,
        pub interactive_spans: Vec<(f32, f32)>,
        pub buttons_left: f32,
        pub max_button: (f32, f32),
    }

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
            for &(l, r) in &c.interactive_spans {
                guard.push((l.round() as i32, r.round() as i32));
            }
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

    pub fn install(
        window: &impl raw_window_handle::HasWindowHandle,
        repaint: impl Fn() + Send + Sync + 'static,
    ) -> bool {
        let Some(hwnd) = hwnd_of(window) else {
            return false;
        };
        let _ = REPAINT.set(Box::new(repaint));

        let dark: i32 = 1;
        let corner: u32 = DWMWCP_ROUND;
        // Subtle slate border color in COLORREF (0x00BBGGRR) matching Palette::BORDER (#252F42).
        let border_color: u32 = 0x0042_2F25;

        unsafe {
            DwmSetWindowAttribute(
                hwnd,
                DWMWA_USE_IMMERSIVE_DARK_MODE,
                (&raw const dark).cast(),
                4,
            );
            DwmSetWindowAttribute(
                hwnd,
                DWMWA_WINDOW_CORNER_PREFERENCE,
                (&raw const corner).cast(),
                4,
            );
            DwmSetWindowAttribute(
                hwnd,
                DWMWA_BORDER_COLOR,
                (&raw const border_color).cast(),
                4,
            );
            SetWindowSubclass(hwnd, Some(subclass_proc), 1, 0);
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
        {
            for &(l, r) in spans.iter() {
                if x >= l && x < r {
                    return HTCLIENT;
                }
            }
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
    pub struct CaptionGeometry {
        pub height: f32,
        pub interactive_spans: Vec<(f32, f32)>,
        pub buttons_left: f32,
        pub max_button: (f32, f32),
    }

    pub fn is_custom_frame_active() -> bool {
        false
    }

    pub fn set_caption(_c: &CaptionGeometry) {}

    pub fn max_button_state() -> (bool, bool) {
        (false, false)
    }

    pub fn install(
        _window: &impl raw_window_handle::HasWindowHandle,
        _repaint: impl Fn() + Send + Sync + 'static,
    ) -> bool {
        false
    }
}

pub use win::{
    CaptionGeometry, install, is_custom_frame_active, max_button_state, set_caption,
};
