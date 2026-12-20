//! `enif service …`: run `enif serve` as a background service.
//!
//! Linux (systemd): system mode (root) uses a dedicated `enif` user, data in `/var/lib/enif` and a
//! unit in `/etc/systemd/system`; `--user` installs a unit in `~/.config/systemd/user`.
//! macOS (launchd): a per-user LaunchAgent in `~/Library/LaunchAgents`.
//! Windows (Task Scheduler): a scheduled task named `"Enif Server"` managed via `schtasks.exe`.

use std::path::PathBuf;
use std::process::Command;

use clap::Subcommand;

const UNIT_NAME: &str = "enif.service";
const SYSTEM_UNIT_DIR: &str = "/etc/systemd/system";
const SYSTEM_USER: &str = "enif";
const SYSTEM_HOME: &str = "/var/lib/enif";
/// Groups that grant access to GPU device nodes on common distributions.
const GPU_GROUPS: [&str; 2] = ["video", "render"];

#[derive(Debug, Subcommand)]
pub enum ServiceAction {
    /// Install, enable and start the service.
    Install {
        /// Install as a per-user service instead of a system service.
        #[arg(long)]
        user: bool,
        /// Address to listen on (e.g. 0.0.0.0 for the whole network).
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        #[arg(long, default_value_t = 1234)]
        port: u16,
    },
    /// Stop, disable and remove the service (data and models are kept).
    Uninstall {
        #[arg(long)]
        user: bool,
    },
    /// Show the service status.
    Status {
        #[arg(long)]
        user: bool,
    },
}

type CliResult = Result<(), Box<dyn std::error::Error>>;

pub fn run(action: ServiceAction) -> CliResult {
    if cfg!(target_os = "macos") {
        return launchd::run(action);
    }
    if cfg!(target_os = "windows") {
        return windows_task::run(action);
    }
    if !cfg!(target_os = "linux") {
        return Err(
            "`enif service` manages systemd (Linux), launchd (macOS), and Task Scheduler (Windows) services. \
                    On other systems run `enif serve` under your service manager of choice."
                .into(),
        );
    }
    match action {
        ServiceAction::Install { user, host, port } => install(user, &host, port),
        ServiceAction::Uninstall { user } => uninstall(user),
        ServiceAction::Status { user } => {
            let mut args = scope_args(user);
            args.extend(["status", "--no-pager", UNIT_NAME]);
            // `systemctl status` exits non-zero when the service is not running; pass that on
            // so scripts can check the result.
            if run_cmd("systemctl", &args)? {
                Ok(())
            } else {
                Err("the Enif service is not running".into())
            }
        }
    }
}

fn scope_args(user: bool) -> Vec<&'static str> {
    if user { vec!["--user"] } else { Vec::new() }
}

fn run_cmd(program: &str, args: &[&str]) -> Result<bool, Box<dyn std::error::Error>> {
    let status = Command::new(program).args(args).status()?;
    Ok(status.success())
}

fn require_root() -> CliResult {
    let output = Command::new("id").arg("-u").output()?;
    if String::from_utf8_lossy(&output.stdout).trim() != "0" {
        return Err(
            "A system service needs root: run with sudo, or pass --user for a per-user service."
                .into(),
        );
    }
    Ok(())
}

fn user_unit_dir() -> Result<PathBuf, Box<dyn std::error::Error>> {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
        .ok_or("cannot determine the user configuration directory")?;
    Ok(base.join("systemd").join("user"))
}

fn unit_file(exe: &str, host: &str, port: u16, system: bool) -> String {
    let identity = if system {
        format!(
            "User={SYSTEM_USER}\nGroup={SYSTEM_USER}\nEnvironment=ENIF_HOME={SYSTEM_HOME}\n\
             WorkingDirectory={SYSTEM_HOME}\nProtectSystem=full\nProtectHome=read-only\n"
        )
    } else {
        String::new()
    };
    let target = if system {
        "multi-user.target"
    } else {
        "default.target"
    };
    format!(
        "[Unit]\n\
         Description=Enif local AI model server\n\
         After=network-online.target\n\
         Wants=network-online.target\n\n\
         [Service]\n\
         Type=simple\n\
         ExecStart={exe} serve --host {host} --port {port}\n\
         {identity}\
         Restart=on-failure\n\
         RestartSec=5\n\
         NoNewPrivileges=true\n\
         KillMode=mixed\n\
         TimeoutStopSec=30\n\n\
         [Install]\n\
         WantedBy={target}\n"
    )
}

fn install(user: bool, host: &str, port: u16) -> CliResult {
    let exe = std::env::current_exe()?;
    let exe = exe.to_string_lossy();
    let unit_path = if user {
        let dir = user_unit_dir()?;
        std::fs::create_dir_all(&dir)?;
        dir.join(UNIT_NAME)
    } else {
        require_root()?;
        ensure_system_user()?;
        PathBuf::from(SYSTEM_UNIT_DIR).join(UNIT_NAME)
    };
    std::fs::write(&unit_path, unit_file(&exe, host, port, !user))?;
    println!("Wrote {}", unit_path.display());

    let scope = scope_args(user);
    let mut reload = scope.clone();
    reload.push("daemon-reload");
    run_cmd("systemctl", &reload)?;
    let mut enable = scope;
    enable.extend(["enable", "--now", UNIT_NAME]);
    if !run_cmd("systemctl", &enable)? {
        return Err("systemctl could not start the service; see `journalctl -u enif`".into());
    }

    println!("Enif is running on port {port}.");
    println!(
        "Open http://<this-host>:{port}/ to finish setup. Remote setup needs the one-time token:"
    );
    if user {
        println!("  journalctl --user -u enif | grep -i 'setup token'");
        println!("To keep it running after you log out: loginctl enable-linger $USER");
    } else {
        println!("  journalctl -u enif | grep -i 'setup token'");
        println!("Or create the first admin directly:");
        println!(
            "  sudo -u {SYSTEM_USER} ENIF_HOME={SYSTEM_HOME} {exe} user add admin --role admin"
        );
    }
    Ok(())
}

fn ensure_system_user() -> CliResult {
    let exists = Command::new("id")
        .arg(SYSTEM_USER)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !exists {
        let created = run_cmd(
            "useradd",
            &[
                "--system",
                "--home-dir",
                SYSTEM_HOME,
                "--create-home",
                "--shell",
                "/usr/sbin/nologin",
                SYSTEM_USER,
            ],
        )?;
        if !created {
            return Err(format!("could not create the '{SYSTEM_USER}' system user").into());
        }
        println!("Created system user '{SYSTEM_USER}' (home {SYSTEM_HOME}).");
    }
    std::fs::create_dir_all(SYSTEM_HOME)?;
    run_cmd(
        "chown",
        &["-R", &format!("{SYSTEM_USER}:{SYSTEM_USER}"), SYSTEM_HOME],
    )?;
    for group in GPU_GROUPS {
        let group_exists = Command::new("getent")
            .args(["group", group])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if group_exists {
            run_cmd("usermod", &["-aG", group, SYSTEM_USER])?;
        }
    }
    Ok(())
}

fn uninstall(user: bool) -> CliResult {
    let unit_path = if user {
        user_unit_dir()?.join(UNIT_NAME)
    } else {
        require_root()?;
        PathBuf::from(SYSTEM_UNIT_DIR).join(UNIT_NAME)
    };
    let mut disable = scope_args(user);
    disable.extend(["disable", "--now", UNIT_NAME]);
    let _ = run_cmd("systemctl", &disable);
    if unit_path.exists() {
        std::fs::remove_file(&unit_path)?;
        println!("Removed {}", unit_path.display());
    }
    let mut reload = scope_args(user);
    reload.push("daemon-reload");
    run_cmd("systemctl", &reload)?;
    if !user {
        println!("Data in {SYSTEM_HOME} and the '{SYSTEM_USER}' user were kept.");
    }
    Ok(())
}

/// macOS: a per-user LaunchAgent. It runs in the logged-in session, where Metal is available
/// (set the Mac to log in automatically to start Enif at boot).
mod launchd {
    use std::path::PathBuf;
    use std::process::Command;

    use super::{CliResult, ServiceAction, run_cmd};

    pub(super) const LABEL: &str = "dev.rennerdo30.enif";
    const LOG_DIR: &str = "Library/Logs/Enif";
    const AGENTS_DIR: &str = "Library/LaunchAgents";
    /// Seconds launchd waits before restarting a crashed server.
    const THROTTLE_SECS: u32 = 5;

    fn home() -> Result<PathBuf, Box<dyn std::error::Error>> {
        std::env::var_os("HOME")
            .map(PathBuf::from)
            .ok_or_else(|| "cannot determine the home directory".into())
    }

    fn plist_path() -> Result<PathBuf, Box<dyn std::error::Error>> {
        Ok(home()?.join(AGENTS_DIR).join(format!("{LABEL}.plist")))
    }

    fn domain() -> Result<String, Box<dyn std::error::Error>> {
        let out = Command::new("id").arg("-u").output()?;
        Ok(format!(
            "gui/{}",
            String::from_utf8_lossy(&out.stdout).trim()
        ))
    }

    fn escape(s: &str) -> String {
        s.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    }

    pub(super) fn plist(exe: &str, host: &str, port: u16, log: &str) -> String {
        let (exe, host, log) = (escape(exe), escape(host), escape(log));
        format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>{LABEL}</string>
  <key>ProgramArguments</key>
  <array>
    <string>{exe}</string><string>serve</string>
    <string>--host</string><string>{host}</string>
    <string>--port</string><string>{port}</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
  <key>ThrottleInterval</key><integer>{THROTTLE_SECS}</integer>
  <key>ProcessType</key><string>Interactive</string>
  <key>StandardOutPath</key><string>{log}</string>
  <key>StandardErrorPath</key><string>{log}</string>
</dict>
</plist>
"#
        )
    }

    pub(super) fn run(action: ServiceAction) -> CliResult {
        match action {
            ServiceAction::Install { host, port, .. } => install(&host, port),
            ServiceAction::Uninstall { .. } => uninstall(),
            ServiceAction::Status { .. } => {
                let target = format!("{}/{LABEL}", domain()?);
                if !run_cmd("launchctl", &["print", &target])? {
                    println!("Enif is not loaded as a launchd service.");
                }
                Ok(())
            }
        }
    }

    fn install(host: &str, port: u16) -> CliResult {
        let exe = std::env::current_exe()?;
        let log_dir = home()?.join(LOG_DIR);
        std::fs::create_dir_all(&log_dir)?;
        let log = log_dir.join("enif.log");
        let path = plist_path()?;
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let domain = domain()?;
        // Replace a previous installation (quietly: on a first install there is nothing to remove).
        let _ = Command::new("launchctl")
            .args(["bootout", &format!("{domain}/{LABEL}")])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
        std::fs::write(
            &path,
            plist(&exe.to_string_lossy(), host, port, &log.to_string_lossy()),
        )?;
        println!("Wrote {}", path.display());
        if !run_cmd(
            "launchctl",
            &["bootstrap", &domain, &path.to_string_lossy()],
        )? {
            return Err("launchctl could not load the service; see `enif service status`".into());
        }
        println!("Enif is running on port {port} (log: {}).", log.display());
        println!("Open http://<this-mac>:{port}/ to finish setup; the setup token is in the log:");
        println!("  grep -i 'setup token' '{}'", log.display());
        println!("It starts when you log in; enable automatic login to start it at boot.");
        Ok(())
    }

    fn uninstall() -> CliResult {
        let _ = run_cmd("launchctl", &["bootout", &format!("{}/{LABEL}", domain()?)]);
        let path = plist_path()?;
        if path.exists() {
            std::fs::remove_file(&path)?;
            println!("Removed {}", path.display());
        }
        println!("Your data and models were kept.");
        Ok(())
    }
}

/// Windows: a Task Scheduler task managed via `schtasks.exe`.
///
/// The XML generator, UTF-16LE encoder, host validator, and status parser are compiled on all
/// platforms so unit tests cover them everywhere.
mod windows_task {
    use std::path::PathBuf;
    use std::process::Command;

    use super::{CliResult, ServiceAction};

    pub(super) const TASK_NAME: &str = "Enif Server";
    const SYSTEM_SID: &str = "S-1-5-18";
    const RESTART_INTERVAL: &str = "PT1M";
    const RESTART_COUNT: u32 = 999;

    pub(super) fn validate_host(host: &str) -> Result<&str, String> {
        if host.is_empty() {
            return Err("invalid --host value: must not be empty".into());
        }
        if host.starts_with('-') {
            return Err(format!(
                "invalid --host value '{host}': must not start with '-'"
            ));
        }
        if host
            .chars()
            .any(|c| c.is_whitespace() || c.is_control() || matches!(c, '"' | '\''))
        {
            return Err(format!(
                "invalid --host value '{host}': must not contain whitespace, control characters, or quotes"
            ));
        }
        Ok(host)
    }

    pub(super) fn escape_xml(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        for ch in s.chars() {
            match ch {
                '&' => out.push_str("&amp;"),
                '<' => out.push_str("&lt;"),
                '>' => out.push_str("&gt;"),
                '"' => out.push_str("&quot;"),
                '\'' => out.push_str("&apos;"),
                _ => out.push(ch),
            }
        }
        out
    }

    pub(super) fn encode_utf16le_bom(text: &str) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(2 + text.len() * 2);
        bytes.extend_from_slice(&[0xFF, 0xFE]);
        for unit in text.encode_utf16() {
            bytes.extend_from_slice(&unit.to_le_bytes());
        }
        bytes
    }

    pub(super) fn task_xml(
        exe: &str,
        host: &str,
        port: u16,
        working_dir: Option<&str>,
        user: bool,
        current_user: Option<&str>,
    ) -> Result<String, String> {
        let host = validate_host(host)?;
        let exe_xml = escape_xml(exe);
        let host_xml = escape_xml(host);
        let user_xml = current_user
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(escape_xml);
        let work_dir_xml = working_dir
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|dir| {
                format!(
                    "\n      <WorkingDirectory>{}</WorkingDirectory>",
                    escape_xml(dir)
                )
            })
            .unwrap_or_default();

        let (trigger, principal) = if user {
            let user_id = user_xml
                .as_deref()
                .map(|u| format!("\n      <UserId>{u}</UserId>"))
                .unwrap_or_default();
            (
                format!(
                    "<LogonTrigger>\n      <Enabled>true</Enabled>{user_id}\n    </LogonTrigger>"
                ),
                format!(
                    "<Principal id=\"Author\">{user_id}\n      <LogonType>InteractiveToken</LogonType>\n      <RunLevel>LeastPrivilege</RunLevel>\n    </Principal>"
                ),
            )
        } else {
            (
                "<BootTrigger>\n      <Enabled>true</Enabled>\n    </BootTrigger>".to_string(),
                format!(
                    "<Principal id=\"Author\">\n      <UserId>{SYSTEM_SID}</UserId>\n      <RunLevel>HighestAvailable</RunLevel>\n    </Principal>"
                ),
            )
        };

        Ok(format!(
            "<?xml version=\"1.0\" encoding=\"UTF-16\"?>\n\
<Task version=\"1.2\" xmlns=\"http://schemas.microsoft.com/windows/2004/02/mit/task\">\n\
  <RegistrationInfo>\n\
    <Description>Enif local AI model server</Description>\n\
  </RegistrationInfo>\n\
  <Triggers>\n\
    {trigger}\n\
  </Triggers>\n\
  <Principals>\n\
    {principal}\n\
  </Principals>\n\
  <Settings>\n\
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>\n\
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>\n\
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>\n\
    <AllowHardTerminate>true</AllowHardTerminate>\n\
    <StartWhenAvailable>true</StartWhenAvailable>\n\
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>\n\
    <IdleSettings>\n\
      <StopOnIdleEnd>false</StopOnIdleEnd>\n\
      <RestartOnIdle>false</RestartOnIdle>\n\
    </IdleSettings>\n\
    <AllowStartOnDemand>true</AllowStartOnDemand>\n\
    <Enabled>true</Enabled>\n\
    <Hidden>true</Hidden>\n\
    <RunOnlyIfIdle>false</RunOnlyIfIdle>\n\
    <WakeToRun>false</WakeToRun>\n\
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>\n\
    <Priority>7</Priority>\n\
    <RestartOnFailure>\n\
      <Interval>{RESTART_INTERVAL}</Interval>\n\
      <Count>{RESTART_COUNT}</Count>\n\
    </RestartOnFailure>\n\
  </Settings>\n\
  <Actions Context=\"Author\">\n\
    <Exec>\n\
      <Command>{exe_xml}</Command>\n\
      <Arguments>serve --host {host_xml} --port {port}</Arguments>{work_dir_xml}\n\
    </Exec>\n\
  </Actions>\n\
</Task>\n"
        ))
    }

    pub(super) fn is_task_running_output(stdout: &str) -> bool {
        stdout.lines().any(|line| {
            line.split_once(':').is_some_and(|(key, value)| {
                key.trim().eq_ignore_ascii_case("status")
                    && value.trim().eq_ignore_ascii_case("running")
            })
        })
    }

    struct TempFileGuard(PathBuf);

    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn current_user_id() -> Option<String> {
        let user = std::env::var("USERNAME").ok()?;
        let user = user.trim();
        if user.is_empty() {
            return None;
        }
        match std::env::var("USERDOMAIN")
            .ok()
            .map(|d| d.trim().to_string())
            .filter(|d| !d.is_empty())
        {
            Some(domain) => Some(format!("{domain}\\{user}")),
            None => Some(user.to_string()),
        }
    }

    pub(super) fn run(action: ServiceAction) -> CliResult {
        match action {
            ServiceAction::Install { user, host, port } => install(user, &host, port),
            ServiceAction::Uninstall { .. } => uninstall(),
            ServiceAction::Status { .. } => status(),
        }
    }

    fn install(user: bool, host: &str, port: u16) -> CliResult {
        let host = validate_host(host)?;
        let exe = std::env::current_exe()?;
        let exe_str = exe.to_string_lossy();
        let working_dir = exe.parent().map(|p| p.to_string_lossy().into_owned());
        let current_user = user.then(current_user_id).flatten();

        let xml = task_xml(
            &exe_str,
            host,
            port,
            working_dir.as_deref(),
            user,
            current_user.as_deref(),
        )?;
        let encoded = encode_utf16le_bom(&xml);

        let temp_path = std::env::temp_dir().join(format!(
            "enif-service-{}-{}.xml",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let _guard = TempFileGuard(temp_path.clone());
        {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp_path)?;
            std::io::Write::write_all(&mut file, &encoded)?;
        }

        let create_out = Command::new("schtasks")
            .args(["/Create", "/F", "/TN", TASK_NAME, "/XML"])
            .arg(&temp_path)
            .output()?;
        drop(_guard);

        if !create_out.status.success() {
            let detail = command_error_text(&create_out);
            let hint = if user {
                ""
            } else {
                " (system boot tasks require an elevated Administrator prompt; or pass --user for a per-user logon task)"
            };
            return Err(
                format!("schtasks /Create failed for task '{TASK_NAME}': {detail}{hint}").into(),
            );
        }

        let run_out = Command::new("schtasks")
            .args(["/Run", "/TN", TASK_NAME])
            .output()?;
        if !run_out.status.success() {
            let detail = command_error_text(&run_out);
            return Err(format!(
                "scheduled task '{TASK_NAME}' was created, but schtasks /Run failed: {detail}"
            )
            .into());
        }

        println!("Installed and started scheduled task '{TASK_NAME}' on port {port}.");
        println!("Open http://127.0.0.1:{port}/ to finish setup.");
        println!("Check status with `enif service status`; remove with `enif service uninstall`.");
        Ok(())
    }

    fn is_task_running_locale_independent() -> Option<bool> {
        let mut child = Command::new("powershell")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                &format!("(Get-ScheduledTask -TaskName '{TASK_NAME}' -ErrorAction Stop).State"),
            ])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .ok()?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            match child.try_wait().ok()? {
                Some(status) => {
                    if !status.success() {
                        return None;
                    }
                    let mut out = String::new();
                    if let Some(mut stdout) = child.stdout.take() {
                        std::io::Read::read_to_string(&mut stdout, &mut out).ok()?;
                    }
                    let state = out.trim();
                    return (!state.is_empty()).then(|| state.eq_ignore_ascii_case("Running"));
                }
                None if std::time::Instant::now() >= deadline => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                None => std::thread::sleep(std::time::Duration::from_millis(50)),
            }
        }
    }

    fn status() -> CliResult {
        let output = Command::new("schtasks")
            .args(["/Query", "/TN", TASK_NAME, "/FO", "LIST", "/V"])
            .output()?;
        if !output.status.success() {
            let detail = command_error_text(&output);
            return Err(format!("scheduled task '{TASK_NAME}' is not installed: {detail}").into());
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        let trimmed = stdout.trim();
        if !trimmed.is_empty() {
            println!("{trimmed}");
        }
        let running =
            is_task_running_locale_independent().unwrap_or_else(|| is_task_running_output(&stdout));
        if running {
            Ok(())
        } else {
            Err(format!("the Enif service task '{TASK_NAME}' is not running").into())
        }
    }

    fn uninstall() -> CliResult {
        let _ = Command::new("schtasks")
            .args(["/End", "/TN", TASK_NAME])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
        let delete_out = Command::new("schtasks")
            .args(["/Delete", "/F", "/TN", TASK_NAME])
            .output()?;
        if !delete_out.status.success() {
            let detail = command_error_text(&delete_out);
            return Err(format!("schtasks /Delete failed for task '{TASK_NAME}': {detail}").into());
        }
        println!("Removed scheduled task '{TASK_NAME}'.");
        println!("Your data and models were kept.");
        Ok(())
    }

    fn command_error_text(output: &std::process::Output) -> String {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stderr = stderr.trim();
        if !stderr.is_empty() {
            return stderr.to_string();
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stdout = stdout.trim();
        if !stdout.is_empty() {
            return stdout.to_string();
        }
        format!("exit code {:?}", output.status.code())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_agent_runs_serve_and_restarts_on_failure() {
        let p = launchd::plist(
            "/Users/a/Applications/Enif & Co/enif",
            "0.0.0.0",
            1234,
            "/Users/a/Library/Logs/Enif/enif.log",
        );
        assert!(p.contains("<string>dev.rennerdo30.enif</string>"));
        assert!(p.contains(
            "<string>/Users/a/Applications/Enif &amp; Co/enif</string><string>serve</string>"
        ));
        assert!(p.contains("<string>--port</string><string>1234</string>"));
        assert!(p.contains("<key>SuccessfulExit</key><false/>"));
    }

    #[test]
    fn system_unit_runs_as_dedicated_user_with_enif_home() {
        let unit = unit_file("/opt/enif/enif", "0.0.0.0", 1234, true);
        assert!(unit.contains("ExecStart=/opt/enif/enif serve --host 0.0.0.0 --port 1234"));
        assert!(unit.contains("User=enif"));
        assert!(unit.contains("Environment=ENIF_HOME=/var/lib/enif"));
        assert!(unit.contains("WantedBy=multi-user.target"));
        let user_unit = unit_file("/home/a/.local/bin/enif", "127.0.0.1", 8080, false);
        assert!(!user_unit.contains("User="));
        assert!(user_unit.contains("WantedBy=default.target"));
    }

    #[test]
    fn windows_task_xml_escapes_entities_and_handles_spaces() {
        let xml = windows_task::task_xml(
            r#"C:\Program Files\Enif & Co\enif.exe"#,
            "0.0.0.0",
            1234,
            Some(r#"C:\Program Files\Enif & Co"#),
            false,
            None,
        )
        .unwrap();
        assert!(xml.starts_with(r#"<?xml version="1.0" encoding="UTF-16"?>"#));
        assert!(xml.contains("<BootTrigger>"));
        assert!(!xml.contains("<LogonTrigger>"));
        assert!(xml.contains("<UserId>S-1-5-18</UserId>"));
        assert!(xml.contains("<RunLevel>HighestAvailable</RunLevel>"));
        assert!(xml.contains("<DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>"));
        assert!(xml.contains("<StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>"));
        assert!(xml.contains("<ExecutionTimeLimit>PT0S</ExecutionTimeLimit>"));
        assert!(xml.contains("<Hidden>true</Hidden>"));
        assert!(xml.contains("<Interval>PT1M</Interval>"));
        assert!(xml.contains("<Count>999</Count>"));
        assert!(xml.contains(r#"<Command>C:\Program Files\Enif &amp; Co\enif.exe</Command>"#));
        assert!(xml.contains("<Arguments>serve --host 0.0.0.0 --port 1234</Arguments>"));
        assert!(
            xml.contains(r#"<WorkingDirectory>C:\Program Files\Enif &amp; Co</WorkingDirectory>"#)
        );

        let encoded = windows_task::encode_utf16le_bom(&xml);
        assert_eq!(&encoded[..2], &[0xFF, 0xFE]);
        let units: Vec<u16> = encoded[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        assert_eq!(String::from_utf16(&units).unwrap(), xml);
    }

    #[test]
    fn windows_task_xml_user_mode_uses_logon_trigger_and_escapes_user() {
        let xml = windows_task::task_xml(
            r#"C:\Users\o'brien\bin\enif.exe"#,
            "::1",
            8080,
            Some(r#"C:\Users\o'brien\bin"#),
            true,
            Some(r#"DOMAIN\user<1>&"x""#),
        )
        .unwrap();
        assert!(xml.contains("<LogonTrigger>"));
        assert!(!xml.contains("<BootTrigger>"));
        assert!(xml.contains("<LogonType>InteractiveToken</LogonType>"));
        assert!(xml.contains("<RunLevel>LeastPrivilege</RunLevel>"));
        assert!(xml.contains(r#"<UserId>DOMAIN\user&lt;1&gt;&amp;&quot;x&quot;</UserId>"#));
        assert!(xml.contains(r#"<Command>C:\Users\o&apos;brien\bin\enif.exe</Command>"#));
        assert!(xml.contains("<Arguments>serve --host ::1 --port 8080</Arguments>"));
    }

    #[test]
    fn windows_task_rejects_invalid_hosts() {
        for bad in [
            "",
            " ",
            "127.0.0.1 --port 9999",
            "host\nname",
            "host\tname",
            "\"0.0.0.0\"",
            "'0.0.0.0'",
            "-flag",
            "bad\0host",
        ] {
            assert!(
                windows_task::validate_host(bad).is_err(),
                "expected invalid host: {bad:?}"
            );
            assert!(
                windows_task::task_xml("enif.exe", bad, 1234, None, true, None).is_err(),
                "expected task_xml error for host: {bad:?}"
            );
        }
        for good in [
            "0.0.0.0",
            "127.0.0.1",
            "localhost",
            "::",
            "::1",
            "[::1]",
            "ai-box.local",
        ] {
            assert_eq!(windows_task::validate_host(good), Ok(good));
        }
    }

    #[test]
    fn windows_task_status_parser_detects_running_state() {
        let running = "TaskName: \\Enif Server\r\nStatus:                       Running\r\n";
        let ready = "TaskName: \\Enif Server\r\nStatus:                       Ready\r\n";
        let disabled = "TaskName: \\Enif Server\r\nStatus:                       Disabled\r\n";
        assert!(windows_task::is_task_running_output(running));
        assert!(!windows_task::is_task_running_output(ready));
        assert!(!windows_task::is_task_running_output(disabled));
        assert!(!windows_task::is_task_running_output(""));
    }
}
