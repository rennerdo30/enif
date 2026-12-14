//! `enif service …`: run `enif serve` as a systemd service on Linux.
//!
//! System mode (root): dedicated `enif` user, data in `/var/lib/enif`, unit in `/etc/systemd/system`.
//! User mode (`--user`): unit in `~/.config/systemd/user`, data in the user's normal directories.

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
    if !cfg!(target_os = "linux") {
        return Err(
            "`enif service` manages systemd services and is only available on Linux. \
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
            run_cmd("systemctl", &args).map(|_| ())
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
