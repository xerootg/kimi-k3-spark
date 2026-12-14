use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = match env::var("CARGO_MANIFEST_DIR") {
        Ok(val) => PathBuf::from(val),
        Err(err) => {
            println!("cargo:warning=missing CARGO_MANIFEST_DIR: {err}");
            std::process::exit(1);
        }
    };

    let glm53_dir = manifest_dir.join("../../../glm53");
    let trellis_hdr = glm53_dir.join("kt_trellis.h");
    let ffi_src = manifest_dir.join("csrc/kt_ffi.c");

    println!("cargo:rerun-if-changed={}", ffi_src.display());
    println!("cargo:rerun-if-changed={}", trellis_hdr.display());

    cc::Build::new()
        .file(&ffi_src)
        .include(&glm53_dir)
        .flag_if_supported("-std=c99")
        .flag_if_supported("-O3")
        .warnings(true)
        .extra_warnings(true)
        .warnings_into_errors(true)
        .compile("wl_kt_ffi");
}
