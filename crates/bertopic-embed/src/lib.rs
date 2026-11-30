//! Document embedders on candle, implementing `bertopic_core::Embedder`.
//!
//! - [`SentenceTransformer`]: a sentence-transformers BERT model, loaded from a
//!   directory or from the Hugging Face Hub. BERTopic's default is
//!   `sentence-transformers/all-MiniLM-L6-v2`. The pipeline follows the model's
//!   `modules.json`: tokenise as its `tokenizer.json` says (truncating to
//!   `max_seq_length`), run BERT, mean-pool over the attention mask, and L2-normalise
//!   when the model has a `Normalize` module.
//! - [`Precomputed`]: looks documents up in a table of vectors, for tests and for
//!   callers who embed elsewhere.
//!
//! Runs on the CPU unless built with the `metal` feature and asked for a Metal
//! device (see `metal_device`, which exists with that feature).

mod bert;
mod precomputed;
mod sentence;

pub use precomputed::Precomputed;
pub use sentence::{SentenceTransformer, cpu_device};

#[cfg(feature = "metal")]
pub use sentence::metal_device;
