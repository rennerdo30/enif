use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        link_macos_clang_rt();
    }
}

/// `ort-sys` links a prebuilt macOS archive that includes CoreML Objective-C++ objects calling
/// `___isPlatformVersionAtLeast`, which lives in Apple Clang's `libclang_rt.osx.a`. Because rustc
/// invokes the linker with `-nodefaultlibs`, that runtime archive is not linked automatically in
/// release builds (thin LTO). Locate it via `clang` and link it statically.
fn link_macos_clang_rt() {
    let clang = std::env::var("CC").unwrap_or_else(|_| "clang".to_string());
    if let Some(dir) = runtime_dir(&clang) {
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib=static=clang_rt.osx");
    } else {
        println!(
            "cargo:warning=could not locate libclang_rt.osx.a via `{clang}`; macOS release linking may fail"
        );
    }
}

fn runtime_dir(clang: &str) -> Option<PathBuf> {
    if let Ok(out) = Command::new(clang).arg("--print-runtime-dir").output()
        && out.status.success()
    {
        let dir = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
        if dir.join("libclang_rt.osx.a").is_file() {
            return Some(dir);
        }
        let darwin = dir.join("lib").join("darwin");
        if darwin.join("libclang_rt.osx.a").is_file() {
            return Some(darwin);
        }
    }
    if let Ok(out) = Command::new(clang)
        .arg("--print-file-name=libclang_rt.osx.a")
        .output()
        && out.status.success()
    {
        let file = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
        if file.is_file() {
            return file.parent().map(PathBuf::from);
        }
    }
    None
}
