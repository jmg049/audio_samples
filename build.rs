//! Build script: prepares the learning guide for rustdoc.
//!
//! The guide chapters in `documentation/guide/` use plain LaTeX maths so that
//! they render in Markdown previews, on GitHub and in the mdBook (`book/`).
//! Rustdoc parses Markdown before KaTeX runs and would mangle that LaTeX, so
//! this script writes a copy of each chapter to `$OUT_DIR/guide/` with every
//! maths span escaped for rustdoc (see `build_support/rustdoc_math.rs`), and
//! with links between chapters (`02_quantisation_dither.md`, which work in a
//! Markdown viewer and in the book) turned into intra-doc links
//! (`crate::guide::c02_quantisation_dither`).
//! `src/guide.rs` includes those copies. Nothing is done for the guide unless
//! the `guide` module is being built (features `educational` and
//! `full`).
//!
//! The two librosa migration documents (`documentation/LIBROSA_MIGRATION.md` and
//! `documentation/MOVING_FROM_LIBROSA_RUST.md`) link to each other by file name,
//! which works on GitHub. With `full` this script writes copies to
//! `$OUT_DIR/migration/` with those links turned into intra-doc links to the
//! modules that render them (`crate::librosa_migration`,
//! `crate::moving_from_librosa_rust`), and `src/lib.rs` includes the copies.

#[path = "build_support/rustdoc_math.rs"]
#[allow(dead_code)]
mod rustdoc_math;

use std::path::{Path, PathBuf};
use std::{env, fs};

/// A build step's error: a message naming the file or variable involved.
type BuildResult<T = ()> = Result<T, String>;

/// The path in the environment variable `name`, which Cargo sets for build scripts.
fn env_path(name: &str) -> BuildResult<PathBuf> {
    env::var(name)
        .map(PathBuf::from)
        .map_err(|e| format!("{name}: {e}"))
}

/// Creates `dir` and its parents.
fn create_dir(dir: &Path) -> BuildResult {
    fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))
}

/// The contents of the UTF-8 text file `path`.
fn read_text(path: &Path) -> BuildResult<String> {
    fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))
}

/// Writes `text` to `path`.
fn write_text(path: &Path, text: &str) -> BuildResult {
    fs::write(path, text).map_err(|e| format!("write {}: {e}", path.display()))
}

fn main() -> BuildResult {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build_support/rustdoc_math.rs");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_EDUCATIONAL");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_FULL");
    if env::var_os("CARGO_FEATURE_FULL").is_none() {
        return Ok(());
    }
    migration_docs()?;
    if env::var_os("CARGO_FEATURE_EDUCATIONAL").is_none() {
        return Ok(());
    }

    let src_dir = env_path("CARGO_MANIFEST_DIR")?
        .join("documentation")
        .join("guide");
    let out_dir = env_path("OUT_DIR")?.join("guide");
    create_dir(&out_dir)?;
    println!("cargo:rerun-if-changed={}", src_dir.display());

    let mut chapters: Vec<PathBuf> = Vec::new();
    let entries = fs::read_dir(&src_dir).map_err(|e| format!("read {}: {e}", src_dir.display()))?;
    for entry in entries {
        let path = entry
            .map_err(|e| format!("read an entry of {}: {e}", src_dir.display()))?
            .path();
        if path.extension().and_then(|e| e.to_str()) == Some("md") {
            chapters.push(path);
        }
    }
    chapters.sort();
    if chapters.is_empty() {
        return Err(format!("no guide chapters found in {}", src_dir.display()));
    }
    let mut links: Vec<(String, String)> = Vec::with_capacity(chapters.len());
    for path in &chapters {
        let file = path
            .file_name()
            .and_then(|f| f.to_str())
            .ok_or_else(|| format!("{}: the file name is not UTF-8", path.display()))?;
        links.push((format!("]({file}"), format!("]({}", rustdoc_path(file))));
    }

    for path in &chapters {
        println!("cargo:rerun-if-changed={}", path.display());
        let text = read_text(path)?;
        let mut escaped =
            rustdoc_math::escape_math(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        for (from, to) in &links {
            escaped = escaped.replace(from.as_str(), to);
        }
        let name = path
            .file_name()
            .ok_or_else(|| format!("{}: no file name", path.display()))?;
        write_text(&out_dir.join(name), &escaped)?;
    }
    Ok(())
}

/// The migration documents and the modules that render them.
const MIGRATION_DOCS: [(&str, &str); 2] = [
    ("LIBROSA_MIGRATION.md", "crate::librosa_migration"),
    (
        "MOVING_FROM_LIBROSA_RUST.md",
        "crate::moving_from_librosa_rust",
    ),
];

/// Writes the migration documents to `$OUT_DIR/migration/` with the links
/// between them pointing at their rustdoc modules.
fn migration_docs() -> BuildResult {
    let src_dir = env_path("CARGO_MANIFEST_DIR")?.join("documentation");
    let out_dir = env_path("OUT_DIR")?.join("migration");
    create_dir(&out_dir)?;
    for (file, _) in MIGRATION_DOCS {
        let path = src_dir.join(file);
        println!("cargo:rerun-if-changed={}", path.display());
        let mut text = read_text(&path)?;
        for (target, module) in MIGRATION_DOCS {
            text = text.replace(&format!("]({target}"), &format!("]({module}"));
        }
        write_text(&out_dir.join(file), &text)?;
    }
    Ok(())
}

/// The rustdoc path of the guide page made from the chapter file `file`:
/// `README.md` is the `guide` module itself, `FOR_INSTRUCTORS.md` is
/// `guide::for_instructors` and `NN_topic.md` is `guide::cNN_topic`
/// (the module names in `src/guide.rs`). Every chapter file ends in `.md`.
fn rustdoc_path(file: &str) -> String {
    let stem = file.strip_suffix(".md").unwrap_or(file);
    match stem {
        "README" => "crate::guide".to_string(),
        "FOR_INSTRUCTORS" => "crate::guide::for_instructors".to_string(),
        _ => format!("crate::guide::c{stem}"),
    }
}
