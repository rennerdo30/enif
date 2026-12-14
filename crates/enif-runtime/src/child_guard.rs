//! Ties `llama-server` child processes to the lifetime of the Enif process, so a crash or hard
//! kill of Enif never leaves model processes behind holding VRAM.
//!
//! - Windows: children join a job object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`; the OS closes
//!   the job handle when Enif exits and terminates every process in the job.
//! - Linux: children request `SIGKILL` when their parent dies (`PR_SET_PDEATHSIG`).
//! - Other systems rely on the normal shutdown path (`kill_on_drop` and explicit unloads).

use tokio::process::{Child, Command};

/// Configures `cmd` before spawning (Linux parent-death signal).
pub fn prepare(cmd: &mut Command) {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: the closure runs in the forked child before exec and only calls the
        // async-signal-safe `prctl`.
        unsafe {
            cmd.pre_exec(|| {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = cmd;
}

/// Registers a spawned child (Windows job object). Failures are logged, not fatal.
pub fn adopt(child: &Child) {
    #[cfg(windows)]
    windows_job::assign(child);
    #[cfg(not(windows))]
    let _ = child;
}

#[cfg(windows)]
mod windows_job {
    use std::sync::OnceLock;

    use tokio::process::Child;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject,
    };

    /// Job handle kept open for the whole process lifetime (stored as `usize` to be `Sync`).
    static JOB: OnceLock<Option<usize>> = OnceLock::new();

    fn job() -> Option<HANDLE> {
        let handle = JOB.get_or_init(|| {
            // SAFETY: plain Win32 calls with valid arguments; the info struct is zero-initialised
            // as the API expects, and the handle is checked before use.
            unsafe {
                let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                if job.is_null() {
                    tracing::warn!("Could not create a job object for model processes");
                    return None;
                }
                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let ok = SetInformationJobObject(
                    job,
                    JobObjectExtendedLimitInformation,
                    std::ptr::from_ref(&info).cast(),
                    u32::try_from(std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>())
                        .unwrap_or(u32::MAX),
                );
                if ok == 0 {
                    tracing::warn!("Could not configure the job object for model processes");
                    return None;
                }
                Some(job as usize)
            }
        });
        handle.map(|h| h as HANDLE)
    }

    pub fn assign(child: &Child) {
        let (Some(job), Some(process)) = (job(), child.raw_handle()) else {
            return;
        };
        // SAFETY: both handles are valid for the duration of the call.
        let ok = unsafe { AssignProcessToJobObject(job, process as HANDLE) };
        if ok == 0 {
            tracing::warn!("Could not attach a model process to the job object");
        }
    }
}
