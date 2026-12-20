//! Optional system-tray minimize support.
//!
//! Uses only already-enabled `windows-sys` features on Windows; non-Windows targets compile a
//! tiny no-op module so Linux and macOS builds need zero extra libraries.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

const PREFS_FILE: &str = "gui-prefs.json";

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GuiPrefs {
    pub minimize_to_tray: bool,
}

pub fn prefs_path() -> PathBuf {
    enif_core::default_data_dir().join(PREFS_FILE)
}

pub fn load_prefs() -> GuiPrefs {
    let path = prefs_path();
    let Ok(raw) = std::fs::read_to_string(path) else {
        return GuiPrefs::default();
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

pub fn save_prefs(prefs: &GuiPrefs) -> Result<(), String> {
    let path = prefs_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let json = serde_json::to_string_pretty(prefs).map_err(|e| e.to_string())?;
    let tmp = path.with_file_name(format!(
        "{PREFS_FILE}.{}.{}.tmp",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| e.to_string())?;
    if let Err(err) = std::io::Write::write_all(&mut file, json.as_bytes()) {
        drop(file);
        let _ = std::fs::remove_file(&tmp);
        return Err(err.to_string());
    }
    drop(file);
    if let Err(err) = std::fs::rename(&tmp, &path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err.to_string());
    }
    Ok(())
}

#[cfg(windows)]
mod platform {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};

    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, WPARAM};
    use windows_sys::Win32::UI::Shell::{
        DefSubclassProc, NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NOTIFYICONDATAW,
        RemoveWindowSubclass, SetWindowSubclass, Shell_NotifyIconW,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        AppendMenuW, CreateIconFromResourceEx, CreatePopupMenu, DestroyIcon, DestroyMenu,
        GetCursorPos, HICON, IDI_APPLICATION, LR_DEFAULTCOLOR, LoadIconW, MF_STRING, PostMessageW,
        SC_MINIMIZE, SW_HIDE, SW_RESTORE, SetForegroundWindow, ShowWindow, TPM_BOTTOMALIGN,
        TPM_NONOTIFY, TPM_RETURNCMD, TPM_RIGHTBUTTON, TrackPopupMenu, WM_APP, WM_CONTEXTMENU,
        WM_DESTROY, WM_LBUTTONDBLCLK, WM_LBUTTONUP, WM_NULL, WM_RBUTTONUP, WM_SYSCOMMAND,
    };

    const SUBCLASS_ID: usize = 2;
    const TRAY_UID: u32 = 1;
    const WM_TRAYICON: u32 = WM_APP + 1;
    const MENU_SHOW: usize = 1;
    const MENU_QUIT: usize = 2;

    static ICON_PNG: &[u8] = include_bytes!("../assets/icon-256.png");

    static HWND_RAW: AtomicIsize = AtomicIsize::new(0);
    static HICON_RAW: AtomicIsize = AtomicIsize::new(0);
    static ICON_OWNED: AtomicBool = AtomicBool::new(false);
    static INSTALLED: AtomicBool = AtomicBool::new(false);
    static ENABLED: AtomicBool = AtomicBool::new(false);
    static ICON_ADDED: AtomicBool = AtomicBool::new(false);
    static QUIT_REQUESTED: AtomicBool = AtomicBool::new(false);
    static REPAINT: OnceLock<Box<dyn Fn() + Send + Sync>> = OnceLock::new();

    fn hwnd_of(window: &impl raw_window_handle::HasWindowHandle) -> Option<HWND> {
        match window.window_handle().ok()?.as_raw() {
            raw_window_handle::RawWindowHandle::Win32(h) => Some(h.hwnd.get() as HWND),
            _ => None,
        }
    }

    fn wide_null(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn make_icon() -> (HICON, bool) {
        unsafe {
            // Vista+ accepts raw PNG bytes directly via CreateIconFromResourceEx.
            let icon = CreateIconFromResourceEx(
                ICON_PNG.as_ptr(),
                ICON_PNG.len() as u32,
                1,
                0x0003_0000,
                32,
                32,
                LR_DEFAULTCOLOR,
            );
            if !icon.is_null() {
                return (icon, true);
            }
            // Shared system icon must never be passed to DestroyIcon.
            (LoadIconW(std::ptr::null_mut(), IDI_APPLICATION), false)
        }
    }

    fn notify_data(hwnd: HWND, icon: HICON) -> NOTIFYICONDATAW {
        let mut tip = [0u16; 128];
        let label: Vec<u16> = "Enif — Local Model Server".encode_utf16().collect();
        let len = label.len().min(tip.len() - 1);
        tip[..len].copy_from_slice(&label[..len]);
        NOTIFYICONDATAW {
            cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
            hWnd: hwnd,
            uID: TRAY_UID,
            uFlags: NIF_MESSAGE | NIF_ICON | NIF_TIP,
            uCallbackMessage: WM_TRAYICON,
            hIcon: icon,
            szTip: tip,
            ..Default::default()
        }
    }

    fn add_icon() {
        if ICON_ADDED.load(Ordering::Relaxed) {
            return;
        }
        let raw_hwnd = HWND_RAW.load(Ordering::Relaxed);
        if raw_hwnd == 0 {
            return;
        }
        let mut raw_icon = HICON_RAW.load(Ordering::Relaxed);
        if raw_icon == 0 {
            let (icon, owned) = make_icon();
            raw_icon = icon as isize;
            ICON_OWNED.store(owned, Ordering::Relaxed);
            HICON_RAW.store(raw_icon, Ordering::Relaxed);
        }
        let nid = notify_data(raw_hwnd as HWND, raw_icon as HICON);
        let ok = unsafe { Shell_NotifyIconW(NIM_ADD, &nid) != 0 };
        if ok {
            ICON_ADDED.store(true, Ordering::Relaxed);
        }
    }

    fn remove_icon() {
        if !ICON_ADDED.swap(false, Ordering::Relaxed) {
            return;
        }
        let raw_hwnd = HWND_RAW.load(Ordering::Relaxed);
        if raw_hwnd == 0 {
            return;
        }
        let nid = NOTIFYICONDATAW {
            cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
            hWnd: raw_hwnd as HWND,
            uID: TRAY_UID,
            ..Default::default()
        };
        unsafe {
            Shell_NotifyIconW(NIM_DELETE, &nid);
        }
    }

    fn destroy_owned_icon() {
        let owned = ICON_OWNED.swap(false, Ordering::Relaxed);
        let raw_icon = HICON_RAW.swap(0, Ordering::Relaxed);
        if owned && raw_icon != 0 {
            unsafe {
                DestroyIcon(raw_icon as HICON);
            }
        }
    }

    fn trigger_repaint() {
        if let Some(f) = REPAINT.get() {
            f();
        }
    }

    pub fn install(
        window: &impl raw_window_handle::HasWindowHandle,
        enabled: bool,
        repaint: impl Fn() + Send + Sync + 'static,
    ) -> bool {
        let Some(hwnd) = hwnd_of(window) else {
            return false;
        };
        let _ = REPAINT.set(Box::new(repaint));
        HWND_RAW.store(hwnd as isize, Ordering::Relaxed);
        ENABLED.store(enabled, Ordering::Relaxed);
        unsafe {
            if SetWindowSubclass(hwnd, Some(subclass_proc), SUBCLASS_ID, 0) == 0 {
                return false;
            }
        }
        INSTALLED.store(true, Ordering::Relaxed);
        if enabled {
            add_icon();
        }
        true
    }

    pub fn is_available() -> bool {
        INSTALLED.load(Ordering::Relaxed)
    }

    pub fn set_enabled(enabled: bool) {
        ENABLED.store(enabled, Ordering::Relaxed);
        if !INSTALLED.load(Ordering::Relaxed) {
            return;
        }
        if enabled {
            add_icon();
        } else {
            remove_icon();
        }
    }

    pub fn hide_window() {
        if !INSTALLED.load(Ordering::Relaxed) {
            return;
        }
        add_icon();
        let raw_hwnd = HWND_RAW.load(Ordering::Relaxed);
        if raw_hwnd != 0 {
            unsafe {
                ShowWindow(raw_hwnd as HWND, SW_HIDE);
            }
        }
    }

    pub fn show_window() {
        let raw_hwnd = HWND_RAW.load(Ordering::Relaxed);
        if raw_hwnd != 0 {
            let hwnd = raw_hwnd as HWND;
            unsafe {
                ShowWindow(hwnd, SW_RESTORE);
                SetForegroundWindow(hwnd);
            }
        }
        trigger_repaint();
    }

    pub fn take_quit_requested() -> bool {
        QUIT_REQUESTED.swap(false, Ordering::Relaxed)
    }

    unsafe fn show_context_menu(hwnd: HWND) {
        unsafe {
            let menu = CreatePopupMenu();
            if menu.is_null() {
                return;
            }
            let show_lbl = wide_null("Show Enif");
            let quit_lbl = wide_null("Quit");
            AppendMenuW(menu, MF_STRING, MENU_SHOW, show_lbl.as_ptr());
            AppendMenuW(menu, MF_STRING, MENU_QUIT, quit_lbl.as_ptr());

            let mut pt = POINT::default();
            GetCursorPos(&mut pt);
            SetForegroundWindow(hwnd);
            let cmd = TrackPopupMenu(
                menu,
                TPM_RETURNCMD | TPM_NONOTIFY | TPM_RIGHTBUTTON | TPM_BOTTOMALIGN,
                pt.x,
                pt.y,
                0,
                hwnd,
                std::ptr::null(),
            ) as usize;
            PostMessageW(hwnd, WM_NULL, 0, 0);
            DestroyMenu(menu);

            match cmd {
                MENU_SHOW => show_window(),
                MENU_QUIT => {
                    QUIT_REQUESTED.store(true, Ordering::Relaxed);
                    remove_icon();
                    trigger_repaint();
                }
                _ => {}
            }
        }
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
                WM_TRAYICON => {
                    let event = (lparam & 0xFFFF) as u32;
                    match event {
                        WM_LBUTTONUP | WM_LBUTTONDBLCLK => show_window(),
                        WM_RBUTTONUP | WM_CONTEXTMENU => show_context_menu(hwnd),
                        _ => {}
                    }
                    0
                }
                WM_SYSCOMMAND
                    if (wparam & 0xFFF0) == SC_MINIMIZE as WPARAM
                        && ENABLED.load(Ordering::Relaxed) =>
                {
                    hide_window();
                    0
                }
                WM_DESTROY => {
                    remove_icon();
                    destroy_owned_icon();
                    INSTALLED.store(false, Ordering::Relaxed);
                    HWND_RAW.store(0, Ordering::Relaxed);
                    RemoveWindowSubclass(hwnd, Some(subclass_proc), SUBCLASS_ID);
                    DefSubclassProc(hwnd, msg, wparam, lparam)
                }
                _ => DefSubclassProc(hwnd, msg, wparam, lparam),
            }
        }
    }
}

#[cfg(not(windows))]
mod platform {
    pub fn install(
        _window: &impl raw_window_handle::HasWindowHandle,
        _enabled: bool,
        _repaint: impl Fn() + Send + Sync + 'static,
    ) -> bool {
        false
    }

    pub fn is_available() -> bool {
        false
    }

    pub fn set_enabled(_enabled: bool) {}

    pub fn hide_window() {}

    pub fn take_quit_requested() -> bool {
        false
    }
}

#[cfg_attr(not(windows), allow(unused_imports))]
pub use platform::{hide_window, install, is_available, set_enabled, take_quit_requested};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gui_prefs_default_is_false_and_roundtrips() {
        let def: GuiPrefs = serde_json::from_str("{}").expect("parse empty");
        assert!(!def.minimize_to_tray);
        let on = GuiPrefs {
            minimize_to_tray: true,
        };
        let raw = serde_json::to_string(&on).expect("serialize");
        let parsed: GuiPrefs = serde_json::from_str(&raw).expect("deserialize");
        assert_eq!(parsed, on);
    }
}
