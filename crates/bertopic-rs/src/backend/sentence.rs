//! The sentence-transformers pipeline for BERT models, on candle.
//!
//! sentence-transformers runs the modules listed in `modules.json` in order. For the
//! BERT models this crate supports that is `Transformer` (tokenise, then BERT), then
//! `Pooling` (mean over the attention mask, per `1_Pooling/config.json`), then
//! optionally `Normalize` (unit L2 length). Tokenisation follows `tokenizer.json`,
//! except that padding and truncation are set the way sentence-transformers sets them:
//! pad each batch to its longest input, and truncate at `max_seq_length` from
//! `sentence_bert_config.json`. `tokenizer.json` itself says 128 for both, which
//! sentence-transformers overrides.

use std::path::{Path, PathBuf};

use crate::{Embedder, Error, Matrix, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use serde::{Deserialize, de::DeserializeOwned};
use tokenizers::{
    PaddingDirection, PaddingParams, PaddingStrategy, Tokenizer, TruncationDirection, TruncationParams,
    TruncationStrategy,
};

use crate::backend::bert::{Bert, BertConfig};

/// sentence-transformers' default batch size for `encode`.
const DEFAULT_BATCH_SIZE: usize = 32;

/// A sentence-transformers BERT model (BERTopic's default is
/// `sentence-transformers/all-MiniLM-L6-v2`), as an [`Embedder`].
///
/// Load it with [`SentenceTransformer::from_hub`] (the Hugging Face cache is used when
/// the files are there) or [`SentenceTransformer::from_dir`]. Output rows are in input
/// order. Batch size and padding change the output only by float rounding (under 1e-5
/// in the parity tests).
///
/// As the model's embedder (this downloads the model on first use):
///
/// ```no_run
/// use bertopic::backend::{SentenceTransformer, cpu_device};
/// use bertopic::cluster::Hdbscan;
/// use bertopic::dimensionality::Umap;
/// use bertopic::vectorizers::{ClassTfidf, CountVectorizer};
/// use bertopic::{BERTopic, Params, RepresentationModel, Stages};
///
/// # fn main() -> bertopic::Result<()> {
/// # let docs: Vec<&str> = Vec::new();
/// let embedder = SentenceTransformer::from_hub("sentence-transformers/all-MiniLM-L6-v2", &cpu_device())?;
/// let stages = Stages {
///     embedder: Some(Box::new(embedder)),
///     reducer: Box::new(Umap::new(42)),
///     clusterer: Box::new(Hdbscan::new(10)),
///     vectorizer: Box::new(CountVectorizer::default()),
///     weighting: Box::new(ClassTfidf::new()),
///     reduction_clusterer: None,
///     representation: RepresentationModel::default(),
/// };
/// let mut model = BERTopic::new(stages, Params::default());
/// let (topics, _) = model.fit_transform(&docs, None)?;
/// # Ok(())
/// # }
/// ```
pub struct SentenceTransformer {
    bert: Bert,
    tokenizer: Tokenizer,
    device: Device,
    dim: usize,
    max_seq_length: usize,
    normalize: bool,
    batch_size: usize,
}

/// One entry of `modules.json`.
#[derive(Deserialize)]
struct ModuleSpec {
    #[serde(rename = "type")]
    kind: String,
    path: String,
}

/// `1_Pooling/config.json`. Only mean pooling is implemented.
#[derive(Deserialize)]
struct PoolingConfig {
    word_embedding_dimension: usize,
    #[serde(default)]
    pooling_mode_cls_token: bool,
    #[serde(default)]
    pooling_mode_mean_tokens: bool,
    #[serde(default)]
    pooling_mode_max_tokens: bool,
    #[serde(default)]
    pooling_mode_mean_sqrt_len_tokens: bool,
    #[serde(default)]
    pooling_mode_weightedmean_tokens: bool,
    #[serde(default)]
    pooling_mode_lasttoken: bool,
}

/// `sentence_bert_config.json`.
#[derive(Deserialize)]
struct SentenceBertConfig {
    max_seq_length: Option<usize>,
}

/// Files a model needs from the Hub, relative to the repository root.
const HUB_FILES: [&str; 6] = [
    "config.json",
    "tokenizer.json",
    "modules.json",
    "sentence_bert_config.json",
    "1_Pooling/config.json",
    "model.safetensors",
];

impl SentenceTransformer {
    /// Load a model from the Hugging Face Hub (`repo_id` such as
    /// `sentence-transformers/all-MiniLM-L6-v2`), downloading into the Hub cache only
    /// the files that are missing from it.
    pub fn from_hub(repo_id: &str, device: &Device) -> Result<Self> {
        Self::from_dir(fetch(repo_id)?, device)
    }

    /// Load a model from a directory holding a sentence-transformers export:
    /// `modules.json`, `config.json`, `tokenizer.json`, `model.safetensors` and the
    /// module folders.
    pub fn from_dir(dir: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let dir = dir.as_ref();
        let config: BertConfig = read_json(&dir.join("config.json"))?;
        if config.hidden_act != "gelu" {
            return Err(Error::Param(format!("unsupported activation {:?}; only gelu is implemented", config.hidden_act)));
        }

        let modules: Vec<ModuleSpec> = read_json(&dir.join("modules.json"))?;
        let mut pooled = false;
        let mut normalize = false;
        for module in &modules {
            match module.kind.as_str() {
                "sentence_transformers.models.Transformer" => {}
                "sentence_transformers.models.Pooling" => {
                    let p: PoolingConfig = read_json(&dir.join(&module.path).join("config.json"))?;
                    let other_modes = p.pooling_mode_cls_token
                        || p.pooling_mode_max_tokens
                        || p.pooling_mode_mean_sqrt_len_tokens
                        || p.pooling_mode_weightedmean_tokens
                        || p.pooling_mode_lasttoken;
                    if !p.pooling_mode_mean_tokens || other_modes {
                        return Err(Error::Param("only mean pooling is implemented".into()));
                    }
                    if p.word_embedding_dimension != config.hidden_size {
                        return Err(Error::Shape(format!(
                            "pooling of {} dimensions over a {}-wide model",
                            p.word_embedding_dimension, config.hidden_size
                        )));
                    }
                    pooled = true;
                }
                "sentence_transformers.models.Normalize" => normalize = true,
                other => return Err(Error::Param(format!("unsupported sentence-transformers module {other}"))),
            }
        }
        if !pooled {
            return Err(Error::Param("modules.json has no Pooling module".into()));
        }

        // sentence-transformers truncates at max_seq_length, capped at the model's
        // positions (SentenceTransformer and Transformer in sentence-transformers).
        let st_config: SentenceBertConfig = read_json(&dir.join("sentence_bert_config.json"))?;
        let max_seq_length = st_config
            .max_seq_length
            .unwrap_or(config.max_position_embeddings)
            .min(config.max_position_embeddings);

        let mut tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| Error::Other(format!("tokenizer.json: {e}")))?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: max_seq_length,
                strategy: TruncationStrategy::LongestFirst,
                stride: 0,
                direction: TruncationDirection::Right,
            }))
            .map_err(|e| Error::Other(format!("truncation: {e}")))?;
        let pad_id = tokenizer.token_to_id("[PAD]").unwrap_or(0);
        tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            direction: PaddingDirection::Right,
            pad_to_multiple_of: None,
            pad_id,
            pad_type_id: 0,
            pad_token: "[PAD]".to_string(),
        }));

        // SAFETY: the weight file is memory-mapped read-only; it must not change while
        // the model is loaded, which is the same contract every candle loader has.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], DType::F32, device) }
            .map_err(err)?;
        let bert = Bert::load(&config, vb).map_err(err)?;

        Ok(Self {
            bert,
            tokenizer,
            device: device.clone(),
            dim: config.hidden_size,
            max_seq_length,
            normalize,
            batch_size: DEFAULT_BATCH_SIZE,
        })
    }

    /// Set how many documents go through the network at once (at least 1; default 32).
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self
    }

    /// The token limit inputs are truncated to.
    pub fn max_seq_length(&self) -> usize {
        self.max_seq_length
    }

    /// The device the model runs on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    fn embed_docs(&self, docs: &[&str]) -> candle_core::Result<Matrix> {
        let mut out = Matrix::zeros(docs.len(), self.dim);
        // Batch documents of similar length together, so each batch pads little.
        let mut order: Vec<usize> = (0..docs.len()).collect();
        order.sort_by_key(|&i| docs[i].len());
        for chunk in order.chunks(self.batch_size) {
            let texts: Vec<&str> = chunk.iter().map(|&i| docs[i]).collect();
            let rows = self.embed_batch(&texts)?;
            for (&i, row) in chunk.iter().zip(&rows) {
                out.row_mut(i).copy_from_slice(row);
            }
        }
        if self.normalize {
            out.normalize_rows();
        }
        Ok(out)
    }

    /// One batch: tokenise (padded to the batch's longest), run BERT, mean-pool.
    fn embed_batch(&self, texts: &[&str]) -> candle_core::Result<Vec<Vec<f32>>> {
        let encodings = self
            .tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(candle_core::Error::msg)?;
        let (b, s) = (encodings.len(), encodings[0].get_ids().len());
        let gather = |f: fn(&tokenizers::Encoding) -> &[u32]| -> Vec<u32> {
            encodings.iter().flat_map(|e| f(e).iter().copied()).collect()
        };
        let ids = Tensor::from_vec(gather(|e| e.get_ids()), (b, s), &self.device)?;
        let type_ids = Tensor::from_vec(gather(|e| e.get_type_ids()), (b, s), &self.device)?;
        let mask = Tensor::from_vec(gather(|e| e.get_attention_mask()), (b, s), &self.device)?;

        let hidden = self.bert.forward(&ids, &type_ids, &mask)?;
        mean_pool(&hidden, &mask)?.to_vec2::<f32>()
    }
}

impl Embedder for SentenceTransformer {
    fn embed(&self, docs: &[&str]) -> Result<Matrix> {
        self.embed_docs(docs).map_err(err)
    }

    fn dim(&self) -> usize {
        self.dim
    }
}

/// Mean over the tokens each sentence really has: the sum of the hidden states where
/// the mask is 1, divided by the number of such tokens (at least 1e-9, as
/// sentence-transformers clamps it). `hidden` is (batch, seq, dim); `mask` is (batch, seq).
fn mean_pool(hidden: &Tensor, mask: &Tensor) -> candle_core::Result<Tensor> {
    let mask = mask.to_dtype(DType::F32)?;
    let summed = hidden.broadcast_mul(&mask.unsqueeze(2)?)?.sum(1)?;
    let counts = mask.sum(1)?.unsqueeze(1)?.clamp(1e-9f64, f64::from(f32::MAX))?;
    summed.broadcast_div(&counts)
}

/// The CPU, the default device.
pub fn cpu_device() -> Device {
    Device::Cpu
}

/// The Metal GPU. Errors when none is available. Needs the `metal` feature.
#[cfg(feature = "metal")]
pub fn metal_device() -> Result<Device> {
    Device::new_metal(0).map_err(err)
}

/// Download the model's files into the Hub cache (only what is missing) and return
/// the snapshot directory they are in.
fn fetch(repo_id: &str) -> Result<PathBuf> {
    use hf_hub::{Repo, RepoType, api::sync::ApiBuilder};
    let api = ApiBuilder::from_env().build().map_err(err)?;
    let repo = api.repo(Repo::with_revision(repo_id.to_string(), RepoType::Model, "main".to_string()));
    let mut config = None;
    for file in HUB_FILES {
        let path = repo.get(file).map_err(|e| Error::Other(format!("fetching {repo_id}/{file}: {e}")))?;
        if file == "config.json" {
            config = Some(path);
        }
    }
    let config = config.ok_or_else(|| Error::Other("config.json missing".into()))?;
    config
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| Error::Other("config.json has no parent folder".into()))
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::Other(format!("{}: {e}", path.display())))?;
    Ok(serde_json::from_str(&text)?)
}

fn err(e: impl std::fmt::Display) -> Error {
    Error::Other(e.to_string())
}
