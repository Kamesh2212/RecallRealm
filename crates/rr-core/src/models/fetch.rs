//! Installing model files: download from the pinned revision, or copy from a local directory
//! (offline install), always verified by SHA-256 before use.
//!
//! A model lives in `<models dir>/<name>/<revision>/`. A file is written under a temporary name,
//! hashed while it is written, and renamed into place only if its checksum matches, so a
//! crash or a bad download never leaves a file that looks installed. Once every file has been
//! verified, a `.verified` manifest records the checksums; later loads check the manifest and
//! the file sizes instead of re-hashing hundreds of megabytes.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use super::{FileSpec, ModelSpec};
use crate::error::{Error, Result};

const MANIFEST: &str = ".verified";

/// Where `spec` is installed under `models_dir`.
fn install_dir(spec: &ModelSpec, models_dir: &Path) -> PathBuf {
    models_dir.join(spec.name).join(spec.revision)
}

fn manifest(spec: &ModelSpec) -> String {
    spec.files
        .iter()
        .map(|f| format!("{}  {}\n", f.sha256, f.path))
        .collect()
}

/// Whether `spec` is installed and verified under `models_dir` (manifest and sizes; no hashing).
pub fn is_installed(spec: &ModelSpec, models_dir: &Path) -> bool {
    let dir = install_dir(spec, models_dir);
    fs::read_to_string(dir.join(MANIFEST)).is_ok_and(|m| m == manifest(spec))
        && spec
            .files
            .iter()
            .all(|f| fs::metadata(dir.join(f.path)).is_ok_and(|m| m.len() == f.size))
}

/// Re-hashes every installed file of `spec` and reports the first that does not match.
pub fn verify(spec: &ModelSpec, models_dir: &Path) -> Result<()> {
    let dir = install_dir(spec, models_dir);
    for f in spec.files {
        let path = dir.join(f.path);
        let got = hash_file(&path).map_err(|e| model_err(spec, format!("{}: {e}", f.path)))?;
        if got != f.sha256 {
            return Err(model_err(
                spec,
                format!("{} has checksum {got}, expected {}", f.path, f.sha256),
            ));
        }
    }
    Ok(())
}

/// The directory holding `spec`'s files, installing them first if needed: downloaded from the
/// pinned revision when `allow_download` (from `HF_ENDPOINT`, default `https://huggingface.co`),
/// otherwise an error that says how to install offline.
pub fn ensure(spec: &ModelSpec, models_dir: &Path, allow_download: bool) -> Result<PathBuf> {
    if is_installed(spec, models_dir) {
        return Ok(install_dir(spec, models_dir));
    }
    if !allow_download {
        let dir = install_dir(spec, models_dir);
        if spec
            .files
            .iter()
            .all(|f| file_matches(&dir.join(f.path), f).unwrap_or(false))
        {
            fs::write(dir.join(MANIFEST), manifest(spec))?;
            return Ok(dir);
        }
        return Err(model_err(
            spec,
            format!(
                "not installed in {} and downloads are off; install it offline from a \
                 directory holding its files (models::install_from), or allow downloads",
                models_dir.display()
            ),
        ));
    }
    let endpoint = std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|e| !e.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".into());
    download(spec, models_dir, &endpoint)
}

/// Downloads whatever of `spec` is missing or wrong from `endpoint` (a Hugging Face compatible
/// server: `{endpoint}/{repo}/resolve/{revision}/{path}`), verifying every file.
pub fn download(spec: &ModelSpec, models_dir: &Path, endpoint: &str) -> Result<PathBuf> {
    let dir = install_dir(spec, models_dir);
    fs::create_dir_all(&dir)?;
    let endpoint = endpoint.trim_end_matches('/');
    for f in spec.files {
        let dest = dir.join(f.path);
        if file_matches(&dest, f)? {
            continue;
        }
        let url = format!(
            "{endpoint}/{}/resolve/{}/{}",
            spec.repo, spec.revision, f.path
        );
        tracing::info!(
            model = spec.name,
            file = f.path,
            bytes = f.size,
            "downloading model file"
        );
        let resp = ureq::get(&url)
            .call()
            .map_err(|e| model_err(spec, format!("download {url}: {e}")))?;
        let mut body = resp.into_body();
        write_verified(spec, f, &mut body.as_reader(), &dest)?;
    }
    fs::write(dir.join(MANIFEST), manifest(spec))?;
    Ok(dir)
}

/// Installs `spec` from a local directory (offline install). `src` may hold the files directly,
/// at their repository paths, or be a Hugging Face cache root that holds the pinned snapshot.
/// Every file is verified; nothing is fetched.
pub fn install_from(spec: &ModelSpec, src: &Path, models_dir: &Path) -> Result<PathBuf> {
    let snapshot = src
        .join(format!("models--{}", spec.repo.replace('/', "--")))
        .join("snapshots")
        .join(spec.revision);
    let src = if snapshot.is_dir() {
        snapshot
    } else {
        src.to_path_buf()
    };
    let dir = install_dir(spec, models_dir);
    fs::create_dir_all(&dir)?;
    for f in spec.files {
        let dest = dir.join(f.path);
        if file_matches(&dest, f)? {
            continue;
        }
        let from = src.join(f.path);
        let mut input =
            File::open(&from).map_err(|e| model_err(spec, format!("{}: {e}", from.display())))?;
        write_verified(spec, f, &mut input, &dest)?;
    }
    fs::write(dir.join(MANIFEST), manifest(spec))?;
    Ok(dir)
}

/// Whether `path` already holds `f` exactly (size first, then hash).
fn file_matches(path: &Path, f: &FileSpec) -> Result<bool> {
    match fs::metadata(path) {
        Ok(m) if m.len() == f.size => Ok(hash_file(path)? == f.sha256),
        Ok(_) => Ok(false),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.into()),
    }
}

/// Streams `input` into `dest` through a temporary file, hashing as it goes, and moves it into
/// place only if size and checksum match.
fn write_verified(spec: &ModelSpec, f: &FileSpec, input: &mut dyn Read, dest: &Path) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = dest.with_file_name(format!(
        "{}.part-{}",
        dest.file_name().unwrap_or_default().to_string_lossy(),
        std::process::id()
    ));
    let result = (|| -> Result<()> {
        let mut out = File::create(&tmp)?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        let mut total = 0u64;
        loop {
            let n = input.read(&mut buf)?;
            if n == 0 {
                break;
            }
            total += n as u64;
            if total > f.size {
                return Err(model_err(
                    spec,
                    format!("{} is larger than expected", f.path),
                ));
            }
            hasher.update(&buf[..n]);
            out.write_all(&buf[..n])?;
        }
        out.sync_all()?;
        let got = hex(&hasher.finalize());
        if total != f.size || got != f.sha256 {
            return Err(model_err(
                spec,
                format!(
                    "{}: got {total} bytes with checksum {got}, expected {} bytes with {}",
                    f.path, f.size, f.sha256
                ),
            ));
        }
        Ok(())
    })();
    if let Err(e) = result {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    fs::rename(&tmp, dest)?;
    Ok(())
}

fn hash_file(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            return Ok(hex(&hasher.finalize()));
        }
        hasher.update(&buf[..n]);
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub(super) fn model_err(spec: &ModelSpec, detail: impl Into<String>) -> Error {
    Error::Model {
        model: spec.name.to_owned(),
        detail: detail.into(),
    }
}
