//! The launcher in C, os/launch.c and os/ortariacore.c, goes in the program: get, run, list, doctor and uninstall are its own, and the
//! advice asks it what fits.  None of its figures is written again in Rust.
fn main() {
    let os = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../os");
    for f in ["launch.c", "ortariacore.c", "models.txt"] {
        println!("cargo:rerun-if-changed={}", os.join(f).display());
    }
    let here = os.join("..").canonicalize().expect("the folder of the sources");
    let version = format!("\"{}\"", env!("CARGO_PKG_VERSION"));
    let mut c = cc::Build::new();
    c.std("gnu11").opt_level(2).warnings(false).define("IN_RUST", None).define("VERSION", &version[..]);
    c.flag_if_supported(format!("-ffile-prefix-map={}=.", here.display()));
    c.file(here.join("os/ortariacore.c")).compile("ortaria_launch");
    if std::env::var("CARGO_CFG_WINDOWS").is_ok() {
        println!("cargo:rustc-link-lib=shell32");
        println!("cargo:rustc-link-lib=user32");
        println!("cargo:rustc-link-lib=advapi32");
    }
}
