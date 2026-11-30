//! The fixture readers in `src/test_support.rs` find and read the Python reference
//! outputs.

mod common;

use bertopic::Csr;
use common::{fixtures_dir, load_fixture, load_matrix_fixture};

#[test]
fn fixtures_dir_is_the_workspace_folder() {
    assert!(fixtures_dir().join("corpus/meanings.txt").exists());
}

#[test]
fn shared_fixtures_load() {
    let docs = load_matrix_fixture("shared/embeddings.json", "embeddings").unwrap();
    assert_eq!((docs.rows(), docs.cols()), (240, 384));
    let words = load_matrix_fixture("shared/vocab_embeddings.json", "embeddings").unwrap();
    assert_eq!(words.cols(), 384);
    let reduced = load_matrix_fixture("shared/pipeline.json", "reduced").unwrap();
    assert_eq!((reduced.rows(), reduced.cols()), (240, 5));
    let p: serde_json::Value = load_fixture("shared/pipeline.json").unwrap();
    let c: Csr = serde_json::from_value(p["c_tf_idf"].clone()).unwrap();
    assert_eq!(c.rows(), p["topic_ids"].as_array().unwrap().len());
}
