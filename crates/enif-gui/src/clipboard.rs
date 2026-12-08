//! The system clipboard for egui text fields.
//!
//! eframe is built without its clipboard feature (its backend pulls in
//! dependencies outside the licence allow list), so egui-winit keeps an
//! in-process string instead: a copy never reached other programs, and
//! Ctrl+V only produced a paste event while that string held text. The
//! app primes that string once with [`PASTE_PRIMER`], gives every paste
//! event the system clipboard text ([`paste_from_system`]) and forwards
//! every copy to the system clipboard ([`forward_copies`]).

use eframe::egui;

/// Placeholder for egui's in-process clipboard; never reaches the system
/// clipboard.
pub const PASTE_PRIMER: &str = "\u{0}enif-paste";

/// Run on every frame's raw input, before egui sees it.
pub fn on_raw_input(raw_input: &mut egui::RawInput) {
    if raw_input
        .events
        .iter()
        .any(|e| matches!(e, egui::Event::Paste(_)))
    {
        paste_from_system(&mut raw_input.events, read_text());
    }
}

/// Run at the end of each frame: primes egui's clipboard once and puts the
/// frame's copies (Ctrl+C, Ctrl+X, Copy buttons) on the system clipboard.
pub fn forward_copies(ctx: &egui::Context, primed: &mut bool) {
    if !*primed {
        ctx.copy_text(PASTE_PRIMER.to_owned());
        *primed = true;
    }
    let last = ctx.output(|o| {
        o.commands.iter().rev().find_map(|c| match c {
            egui::OutputCommand::CopyText(t) if t != PASTE_PRIMER => Some(t.clone()),
            _ => None,
        })
    });
    if let Some(text) = last
        && !write_text(&text)
    {
        tracing::warn!("could not put copied text on the system clipboard");
    }
}

/// Give every paste event the system clipboard text instead of egui's
/// in-process copy. Without clipboard text the paste is dropped.
pub fn paste_from_system(events: &mut Vec<egui::Event>, system: Option<String>) {
    let system = system
        .map(|t| t.replace("\r\n", "\n"))
        .filter(|t| !t.is_empty());
    events.retain_mut(|e| match e {
        egui::Event::Paste(text) => match &system {
            Some(s) => {
                text.clone_from(s);
                true
            }
            None => false,
        },
        _ => true,
    });
}

/// Read text from the system clipboard.
pub fn read_text() -> Option<String> {
    #[cfg(windows)]
    return win::read_text();
    #[cfg(target_os = "macos")]
    return unix::read_from(std::process::Command::new("pbpaste"));
    #[cfg(all(unix, not(target_os = "macos")))]
    return unix::read_from({
        let mut c = std::process::Command::new("wl-paste");
        c.arg("-n");
        c
    })
    .or_else(|| {
        let mut c = std::process::Command::new("xclip");
        c.args(["-selection", "clipboard", "-o"]);
        unix::read_from(c)
    });
}

/// Put text on the system clipboard; false when that failed.
pub fn write_text(text: &str) -> bool {
    #[cfg(windows)]
    return win::write_text(text);
    #[cfg(target_os = "macos")]
    return unix::pipe_to(std::process::Command::new("pbcopy"), text);
    #[cfg(all(unix, not(target_os = "macos")))]
    return unix::pipe_to(std::process::Command::new("wl-copy"), text) || {
        let mut c = std::process::Command::new("xclip");
        c.args(["-selection", "clipboard"]);
        unix::pipe_to(c, text)
    };
}

#[cfg(unix)]
mod unix {
    use std::io::Write;
    use std::process::{Command, Stdio};

    pub fn pipe_to(mut command: Command, text: &str) -> bool {
        let Ok(mut child) = command.stdin(Stdio::piped()).spawn() else {
            return false;
        };
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(text.as_bytes());
        }
        child.wait().map(|s| s.success()).unwrap_or(false)
    }

    pub fn read_from(mut command: Command) -> Option<String> {
        let out = command.output().ok()?;
        out.status
            .success()
            .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
    }
}

#[cfg(windows)]
mod win {
    use windows_sys::Win32::Foundation::{GlobalFree, HANDLE};
    use windows_sys::Win32::System::DataExchange::{
        CloseClipboard, EmptyClipboard, GetClipboardData, OpenClipboard, SetClipboardData,
    };
    use windows_sys::Win32::System::Memory::{
        GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalUnlock,
    };
    use windows_sys::Win32::System::Ole::CF_UNICODETEXT;

    /// Closes the clipboard when dropped.
    struct Open;

    impl Open {
        fn new() -> Option<Open> {
            // SAFETY: a null owner window is allowed; a successful open is
            // paired with CloseClipboard in Drop.
            (unsafe { OpenClipboard(std::ptr::null_mut()) } != 0).then_some(Open)
        }
    }

    impl Drop for Open {
        fn drop(&mut self) {
            // SAFETY: only constructed after a successful OpenClipboard.
            unsafe { CloseClipboard() };
        }
    }

    pub fn write_text(text: &str) -> bool {
        let data: Vec<u16> = text.encode_utf16().chain(Some(0)).collect();
        let bytes = data.len() * 2;
        let Some(_open) = Open::new() else {
            return false;
        };
        // SAFETY: the clipboard is open (guard above). The global block is
        // allocated with the required size, locked, filled with exactly
        // `bytes` bytes and unlocked before ownership passes to the system
        // via SetClipboardData. On failure we free the block ourselves.
        unsafe {
            EmptyClipboard();
            let block = GlobalAlloc(GMEM_MOVEABLE, bytes);
            if block.is_null() {
                return false;
            }
            let dst = GlobalLock(block) as *mut u16;
            if dst.is_null() {
                GlobalFree(block);
                return false;
            }
            std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
            GlobalUnlock(block);
            if SetClipboardData(CF_UNICODETEXT as u32, block as HANDLE).is_null() {
                GlobalFree(block);
                return false;
            }
        }
        true
    }

    pub fn read_text() -> Option<String> {
        let _open = Open::new()?;
        // SAFETY: the clipboard is open. The handle belongs to the system;
        // we only lock it, read up to the terminating NUL and unlock it.
        unsafe {
            let handle = GetClipboardData(CF_UNICODETEXT as u32);
            if handle.is_null() {
                return None;
            }
            let src = GlobalLock(handle) as *const u16;
            if src.is_null() {
                return None;
            }
            let mut len = 0usize;
            while *src.add(len) != 0 {
                len += 1;
            }
            let text = String::from_utf16_lossy(std::slice::from_raw_parts(src, len));
            GlobalUnlock(handle);
            Some(text)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paste_carries_the_system_clipboard() {
        let mut events = vec![
            egui::Event::Text("a".into()),
            egui::Event::Paste(PASTE_PRIMER.into()),
        ];
        paste_from_system(&mut events, Some("line 1\r\nline 2".into()));
        assert_eq!(
            events,
            [
                egui::Event::Text("a".into()),
                egui::Event::Paste("line 1\nline 2".into()),
            ]
        );
    }

    #[test]
    fn paste_without_clipboard_text_is_dropped() {
        for system in [None, Some(String::new())] {
            let mut events = vec![egui::Event::Paste(PASTE_PRIMER.into()), egui::Event::Copy];
            paste_from_system(&mut events, system);
            assert_eq!(events, [egui::Event::Copy]);
        }
    }

    #[test]
    fn copies_are_forwarded_but_never_the_primer() {
        let ctx = egui::Context::default();
        let mut primed = false;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            forward_copies(ui.ctx(), &mut primed);
        });
        out.textures_delta.clear();
        assert!(primed);
        assert!(
            out.platform_output
                .commands
                .contains(&egui::OutputCommand::CopyText(PASTE_PRIMER.to_owned()))
        );
    }
}
