//! Shared by the integration tests: the readers for the Python reference outputs in the
//! workspace's `fixtures/` folder (the same file the unit tests use,
//! `src/test_support.rs`), and the test doubles and corpus helpers of the pipeline and
//! representation tests.
//!
//! Each test binary compiles all of it and uses part, hence `allow(dead_code)`.

#![allow(dead_code)]

use bertopic::{Error, Matrix, Result};

#[path = "../../src/test_support.rs"]
mod test_support;

pub mod pipeline;
pub mod represent;

pub use test_support::{fixtures_dir, load_fixture, load_matrix_fixture, matrix_from_fixture};
