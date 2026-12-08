// Embeds the Windows application icon into enif-gui.exe; a no-op elsewhere.
fn main() {
    println!("cargo:rerun-if-changed=enif.rc");
    println!("cargo:rerun-if-changed=enif.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
        && let Err(e) = embed_resource::compile("enif.rc", embed_resource::NONE).manifest_optional()
    {
        println!("cargo:warning=exe icon not embedded: {e}");
    }
}
