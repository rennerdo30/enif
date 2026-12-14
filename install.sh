#!/bin/sh
# Enif installer for Linux and macOS.
#
#   curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh | sudo sh -s -- --system
#   curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh | sh -s -- update
#   curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh | sh -s -- uninstall
#
# Actions: install (default), update, uninstall
# Options:
#   --system          Install for the whole machine: /opt/enif, a dedicated `enif` user and a
#                     systemd service listening on the network (needs root). Default: current user.
#   --gui             Also install the desktop app (Linux x86_64, macOS). Default: server/CLI only;
#                     on a desktop session you are asked.
#   --no-gui          Never install or ask about the desktop app.
#   --host ADDR       Listen address of the system service (default 0.0.0.0).
#   --port PORT       Port of the system service (default 1234).
#   --no-service      With --system: do not install the systemd service.
#   --no-runtime      Skip downloading the llama.cpp runtime for this machine's GPU.
#   --version TAG     Install a specific release (e.g. v0.2.0). Default: newest release.
#   --archive FILE    Install from a local release archive instead of downloading.
#   --purge           With uninstall: also delete models, runtimes, accounts and settings.
#   --yes             Do not ask questions.
#
# Every download is verified against the release's SHA256SUMS.txt.

set -eu

main() {
    repo="rennerdo30/enif"
    action="install"
    mode="user"
    gui="ask"
    host="0.0.0.0"
    port="1234"
    service=1
    runtime=1
    version=""
    archive=""
    purge=0
    assume_yes=0

    case "${1:-}" in
        install|update|uninstall) action=$1; shift ;;
    esac
    while [ $# -gt 0 ]; do
        case "$1" in
            --system) mode="system" ;;
            --user) mode="user" ;;
            --gui) gui="yes" ;;
            --no-gui) gui="no" ;;
            --host) shift; host=${1:?--host needs a value} ;;
            --port) shift; port=${1:?--port needs a value} ;;
            --no-service) service=0 ;;
            --no-runtime) runtime=0 ;;
            --version) shift; version=${1:?--version needs a value} ;;
            --archive) shift; archive=${1:?--archive needs a file} ;;
            --purge) purge=1 ;;
            --yes|-y) assume_yes=1 ;;
            -h|--help) sed -n '2,30p' "$0" 2>/dev/null || echo "See https://github.com/$repo"; return 0 ;;
            *) die "unknown option: $1" ;;
        esac
        shift
    done

    if [ "$mode" = "system" ]; then
        app_dir="/opt/enif"
        bin_dir="/usr/local/bin"
        data_dir="/var/lib/enif"
    else
        app_dir="${HOME:?HOME is not set}/.local/lib/enif"
        bin_dir="$HOME/.local/bin"
        data_dir="${XDG_DATA_HOME:-$HOME/.local/share}/enif"
    fi
    marker="$app_dir/.enif-install"

    if [ "$action" = "uninstall" ]; then
        uninstall
        return 0
    fi

    detect_platform
    if [ "$mode" = "system" ]; then require_root; fi
    if [ "$action" = "update" ]; then
        [ -f "$marker" ] || die "no $mode installation found in $app_dir (use install)"
        # shellcheck disable=SC1090
        . "$marker"
        gui=${installed_gui:-no}
    fi
    choose_gui

    tmp=$(mktemp -d 2>/dev/null || mktemp -d -t enif)
    trap 'rm -rf "$tmp"' EXIT INT TERM

    fetch_release
    install_files
    if [ "$action" = "install" ]; then
        if [ "$runtime" -eq 1 ]; then install_runtime; fi
        if [ "$mode" = "system" ] && [ "$service" -eq 1 ]; then
            setup_service
        fi
    else
        restart_service
    fi
    summary
}

say() { printf '%s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

ask() {
    # ask "question" default(y|n) -> returns 0 for yes
    [ "$assume_yes" -eq 1 ] && { [ "$2" = "y" ]; return; }
    if [ -r /dev/tty ] && (exec </dev/tty) 2>/dev/null; then
        printf '%s [%s] ' "$1" "$([ "$2" = y ] && echo Y/n || echo y/N)" >/dev/tty
        read -r reply </dev/tty || reply=""
        case "$reply" in
            [Yy]*) return 0 ;;
            [Nn]*) return 1 ;;
            *) [ "$2" = "y" ] ;;
        esac
    else
        [ "$2" = "y" ]
    fi
}

detect_platform() {
    os=$(uname -s)
    arch=$(uname -m)
    case "$os" in
        Linux) os="linux" ;;
        Darwin) os="macos" ;;
        *) die "unsupported system: $os (Windows users: download the setup.exe from GitHub Releases)" ;;
    esac
    case "$arch" in
        x86_64|amd64) arch="x86_64" ;;
        aarch64|arm64) arch="aarch64" ;;
        *) die "unsupported CPU architecture: $arch" ;;
    esac
    if [ "$os" = "macos" ] && [ "$arch" != "aarch64" ]; then
        die "Enif for macOS requires Apple Silicon"
    fi
    if [ "$os" = "macos" ] && [ "$mode" = "system" ]; then
        die "--system installs a systemd service and is only available on Linux"
    fi
}

require_root() {
    if [ "$(id -u)" -ne 0 ]; then
        die "--system needs root. Run: curl -fsSL https://raw.githubusercontent.com/$repo/main/install.sh | sudo sh -s -- --system"
    fi
    have systemctl || [ "$service" -eq 0 ] || die "systemd not found; rerun with --no-service and start 'enif serve' yourself"
}

choose_gui() {
    if [ "$os" = "macos" ]; then
        gui="yes" # the macOS archive always contains both binaries
        return
    fi
    if [ "$gui" = "ask" ]; then
        gui="no"
        if [ "$mode" = "user" ] && [ "$arch" = "x86_64" ] && { [ -n "${DISPLAY:-}" ] || [ -n "${WAYLAND_DISPLAY:-}" ]; }; then
            if ask "This looks like a desktop session. Also install the Enif desktop app?" n; then
                gui="yes"
            fi
        fi
    fi
    if [ "$gui" = "yes" ] && [ "$arch" != "x86_64" ]; then
        warn "the desktop app is only built for Linux x86_64; installing the server/CLI only"
        gui="no"
    fi
}

download() {
    # download URL FILE
    if have curl; then
        curl -fsSL --retry 3 -o "$2" "$1"
    elif have wget; then
        wget -q -O "$2" "$1"
    else
        die "curl or wget is required"
    fi
}

download_stdout() {
    if have curl; then curl -fsSL --retry 3 "$1"; else wget -q -O - "$1"; fi
}

sha256_of() {
    if have sha256sum; then
        sha256sum "$1" | awk '{print $1}'
    elif have shasum; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        die "sha256sum or shasum is required to verify the download"
    fi
}

fetch_release() {
    if [ "$os" = "macos" ]; then
        flavor="macos-aarch64"
    elif [ "$gui" = "yes" ]; then
        flavor="linux-x86_64"
    else
        flavor="linux-$arch-server"
    fi

    if [ -n "$archive" ]; then
        [ -f "$archive" ] || die "archive not found: $archive"
        package="$archive"
        say "Installing from $archive (not verified: local archive)"
        return
    fi

    if [ -z "$version" ]; then
        api="https://api.github.com/repos/$repo/releases"
        version=$(download_stdout "$api/latest" 2>/dev/null | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -n 1 || true)
        if [ -z "$version" ]; then
            # No stable release yet: take the newest published pre-release.
            version=$(download_stdout "$api?per_page=1" | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -n 1 || true)
        fi
        [ -n "$version" ] || die "could not determine the latest release (GitHub API unreachable or rate-limited); pass --version"
    fi
    plain=${version#v}
    asset="enif-$plain-$flavor.tar.gz"
    base="https://github.com/$repo/releases/download/$version"

    say "Downloading Enif $version ($flavor)..."
    download "$base/$asset" "$tmp/$asset" || die "download failed: $base/$asset"
    download "$base/SHA256SUMS.txt" "$tmp/SHA256SUMS.txt" || die "could not download SHA256SUMS.txt"
    expected=$(awk -v f="$asset" '$2 == f || $2 == "*"f {print $1}' "$tmp/SHA256SUMS.txt")
    [ -n "$expected" ] || die "$asset is not listed in SHA256SUMS.txt"
    actual=$(sha256_of "$tmp/$asset")
    [ "$expected" = "$actual" ] || die "checksum mismatch for $asset (expected $expected, got $actual)"
    say "Checksum verified."
    package="$tmp/$asset"
}

install_files() {
    mkdir -p "$tmp/unpack"
    tar -xzf "$package" -C "$tmp/unpack"
    src=$(find "$tmp/unpack" -type f -name enif -perm -u+x | head -n 1)
    [ -n "$src" ] || die "archive does not contain the enif binary"
    src_dir=$(dirname "$src")

    mkdir -p "$app_dir" "$bin_dir"
    # Replace binaries atomically so a running service keeps its old inode until restart.
    for name in enif enif-gui; do
        if [ -f "$src_dir/$name" ] && { [ "$name" = "enif" ] || [ "$gui" = "yes" ]; }; then
            cp "$src_dir/$name" "$app_dir/.$name.new"
            chmod 755 "$app_dir/.$name.new"
            mv -f "$app_dir/.$name.new" "$app_dir/$name"
            ln -sf "$app_dir/$name" "$bin_dir/$name"
        fi
    done
    for doc in LICENSE.txt THIRD-PARTY-NOTICES.txt; do
        if [ -f "$src_dir/$doc" ]; then cp "$src_dir/$doc" "$app_dir/$doc"; fi
    done
    {
        echo "installed_version=${version:-local}"
        echo "installed_gui=$gui"
        echo "installed_mode=$mode"
    } >"$marker"
    say "Installed $("$app_dir/enif" --version 2>/dev/null || echo enif) to $app_dir"
}

as_service_user() {
    if have runuser; then
        runuser -u enif -- env ENIF_HOME="$data_dir" "$@"
    else
        su -s /bin/sh enif -c "ENIF_HOME='$data_dir' $*"
    fi
}

install_runtime() {
    say "Installing the llama.cpp runtime for this machine's GPU..."
    if [ "$mode" = "system" ]; then
        if ! id enif >/dev/null 2>&1; then
            useradd --system --home-dir "$data_dir" --create-home --shell /usr/sbin/nologin enif
        fi
        mkdir -p "$data_dir"
        chown -R enif:enif "$data_dir"
        as_service_user "$app_dir/enif" runtime install || warn "runtime install failed; install it later from the web UI (Hardware & Runtime)"
    else
        "$app_dir/enif" runtime install || warn "runtime install failed; run 'enif runtime install' later"
    fi
}

setup_service() {
    "$app_dir/enif" service install --host "$host" --port "$port"
}

restart_service() {
    if [ "$mode" = "system" ] && have systemctl && systemctl is-active --quiet enif 2>/dev/null; then
        systemctl restart enif && say "Restarted the enif service."
    elif [ "$mode" = "user" ] && have systemctl && systemctl --user is-active --quiet enif 2>/dev/null; then
        systemctl --user restart enif && say "Restarted the enif user service."
    fi
}

summary() {
    say ""
    if [ "$mode" = "system" ]; then
        if [ "$service" -eq 1 ] && [ "$action" = "install" ]; then
            say "Enif runs as a service on port $port. Open http://<this-server>:$port/ to create the admin account."
            say "Remote first-run setup asks for a one-time token:  journalctl -u enif | grep -i 'setup token'"
        fi
        say "Manage it with: systemctl status enif  ·  enif --help"
    else
        case ":$PATH:" in
            *":$bin_dir:"*) ;;
            *) say "Add $bin_dir to your PATH, e.g.: echo 'export PATH=\"$bin_dir:\$PATH\"' >> ~/.profile" ;;
        esac
        say "Start the server:   enif serve        (web UI at http://127.0.0.1:1234/)"
        say "Run it as a service: enif service install --user"
        if [ "$gui" = "yes" ]; then say "Desktop app:        enif-gui"; fi
    fi
}

uninstall() {
    if [ "$mode" = "system" ]; then
        [ "$(id -u)" -eq 0 ] || die "uninstalling the system installation needs root (sudo)"
        if [ -x "$app_dir/enif" ] && have systemctl; then
            "$app_dir/enif" service uninstall || true
        fi
    elif [ -x "$app_dir/enif" ] && have systemctl && [ -f "${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/enif.service" ]; then
        "$app_dir/enif" service uninstall --user || true
    fi
    for name in enif enif-gui; do
        link="$bin_dir/$name"
        if [ -L "$link" ] && [ "$(readlink "$link")" = "$app_dir/$name" ]; then
            rm -f "$link"
        fi
    done
    if [ -f "$marker" ]; then
        rm -rf "$app_dir"
        say "Removed $app_dir"
    else
        say "No $mode installation found in $app_dir"
    fi
    if [ "$purge" -eq 1 ]; then
        # --purge with --yes is an explicit request; only an interactive run asks.
        if [ "$assume_yes" -eq 1 ] || ask "Delete ALL models, runtimes, accounts and settings in $data_dir?" n; then
            rm -rf "$data_dir"
            if [ "$mode" = "user" ]; then rm -rf "${XDG_CONFIG_HOME:-$HOME/.config}/enif"; fi
            if [ "$mode" = "system" ] && id enif >/dev/null 2>&1; then
                userdel enif 2>/dev/null || true
            fi
            say "Deleted Enif data."
        fi
    else
        say "Models, runtimes, accounts and settings in $data_dir were kept (use --purge to delete them)."
    fi
}

main "$@"
