//! Reading the Python reference outputs in the workspace's `fixtures/` folder, for the
//! tests. Not part of the published API: the library's unit tests declare this module
//! under `cfg(test)`, and the integration tests and the benchmark example include the
//! same file by path (`tests/common/mod.rs`, `examples/newsgroups.rs`). Each includer
//! has `Error`, `Matrix` and `Result` in scope in the parent module.

#![allow(dead_code)]

use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde::de::DeserializeOwned;

use super::{Error, Matrix, Result};

/// The workspace's fixtures/ folder, where the Python reference outputs live.
pub fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

/// Read a JSON fixture by its path under fixtures/.
pub fn load_fixture<T: DeserializeOwned>(rel: &str) -> Result<T> {
    let path = fixtures_dir().join(rel);
    let text = std::fs::read_to_string(&path).map_err(|e| Error::Other(format!("{}: {e}", path.display())))?;
    Ok(serde_json::from_str(&text)?)
}

/// A matrix as the fixtures store it: inline `data`, or `f32_file` naming a file of
/// little-endian f32 beside the JSON (used for large embedding matrices).
#[derive(Deserialize)]
struct MatrixFixture {
    rows: usize,
    cols: usize,
    data: Option<Vec<f32>>,
    f32_file: Option<String>,
}

/// Read a matrix from a fixture JSON value, given the folder its `f32_file` is in.
pub fn matrix_from_fixture(value: &serde_json::Value, dir: &Path) -> Result<Matrix> {
    let m: MatrixFixture = serde_json::from_value(value.clone())?;
    let data = match (m.data, m.f32_file) {
        (Some(d), _) => d,
        (None, Some(f)) => {
            let bytes = std::fs::read(dir.join(&f)).map_err(|e| Error::Other(format!("{f}: {e}")))?;
            if bytes.len() % 4 != 0 {
                return Err(Error::Shape(format!("{f}: {} bytes is not a whole number of f32", bytes.len())));
            }
            bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
        }
        (None, None) => return Err(Error::Other("matrix fixture has neither data nor f32_file".into())),
    };
    Matrix::new(m.rows, m.cols, data)
}

/// Read the matrix at `field` of the JSON fixture `rel` under fixtures/.
pub fn load_matrix_fixture(rel: &str, field: &str) -> Result<Matrix> {
    let path = fixtures_dir().join(rel);
    let value: serde_json::Value = load_fixture(rel)?;
    let m = value.get(field).ok_or_else(|| Error::Other(format!("{rel} has no field {field}")))?;
    matrix_from_fixture(m, path.parent().unwrap_or(&fixtures_dir()))
}
