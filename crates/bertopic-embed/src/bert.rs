//! The BERT encoder (Devlin et al., 2019) on candle-nn: embeddings, then
//! `num_hidden_layers` blocks of multi-head self-attention and a GELU feed-forward
//! network, each with a residual connection and LayerNorm after it. This matches
//! transformers' `BertModel` without the pooler, which sentence-transformers does not
//! use for these models.

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{Embedding, LayerNorm, Linear, Module, VarBuilder, embedding, layer_norm, linear, ops::softmax_last_dim};
use serde::Deserialize;

/// The fields of a BERT `config.json` that the encoder reads. Other fields are ignored.
#[derive(Clone, Debug, Deserialize)]
pub struct BertConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    #[serde(default = "default_type_vocab_size")]
    pub type_vocab_size: usize,
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f64,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
}

fn default_type_vocab_size() -> usize {
    2
}

fn default_layer_norm_eps() -> f64 {
    1e-12
}

fn default_hidden_act() -> String {
    "gelu".to_string()
}

struct Embeddings {
    word: Embedding,
    position: Embedding,
    token_type: Embedding,
    norm: LayerNorm,
}

/// One transformer block: self-attention, then the feed-forward network.
struct Layer {
    query: Linear,
    key: Linear,
    value: Linear,
    attn_out: Linear,
    attn_norm: LayerNorm,
    intermediate: Linear,
    output: Linear,
    output_norm: LayerNorm,
    heads: usize,
    head_dim: usize,
}

/// The encoder: token, position and segment embeddings, then the blocks.
pub struct Bert {
    embeddings: Embeddings,
    layers: Vec<Layer>,
    max_positions: usize,
}

impl Layer {
    fn load(cfg: &BertConfig, vb: VarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let attention = vb.pp("attention");
        let self_attn = attention.pp("self");
        let attn_output = attention.pp("output");
        let inter = vb.pp("intermediate");
        let output = vb.pp("output");
        Ok(Self {
            query: linear(h, h, self_attn.pp("query"))?,
            key: linear(h, h, self_attn.pp("key"))?,
            value: linear(h, h, self_attn.pp("value"))?,
            attn_out: linear(h, h, attn_output.pp("dense"))?,
            attn_norm: layer_norm(h, cfg.layer_norm_eps, attn_output.pp("LayerNorm"))?,
            intermediate: linear(h, cfg.intermediate_size, inter.pp("dense"))?,
            output: linear(cfg.intermediate_size, h, output.pp("dense"))?,
            output_norm: layer_norm(h, cfg.layer_norm_eps, output.pp("LayerNorm"))?,
            heads: cfg.num_attention_heads,
            head_dim: h / cfg.num_attention_heads,
        })
    }

    /// `x` is (batch, seq, hidden); `mask` is (batch, 1, 1, seq) with 0 for tokens to
    /// attend to and a large negative number for padding.
    fn forward(&self, x: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let split_heads = |t: Tensor| t.reshape((b, s, self.heads, self.head_dim))?.transpose(1, 2)?.contiguous();
        let q = split_heads(self.query.forward(x)?)?;
        let k = split_heads(self.key.forward(x)?)?;
        let v = split_heads(self.value.forward(x)?)?;

        let scores = q.matmul(&k.transpose(2, 3)?.contiguous()?)?;
        let scores = scores.affine(1.0 / (self.head_dim as f64).sqrt(), 0.0)?;
        let probs = softmax_last_dim(&scores.broadcast_add(mask)?)?;
        let context = probs
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.heads * self.head_dim))?;

        let attn = self.attn_norm.forward(&(self.attn_out.forward(&context)? + x)?)?;
        let hidden = self.intermediate.forward(&attn)?.gelu_erf()?;
        self.output_norm.forward(&(self.output.forward(&hidden)? + attn)?)
    }
}

impl Bert {
    /// Build the encoder from weights under `vb` (`embeddings.*`, `encoder.layer.*`).
    pub fn load(cfg: &BertConfig, vb: VarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let emb = vb.pp("embeddings");
        let embeddings = Embeddings {
            word: embedding(cfg.vocab_size, h, emb.pp("word_embeddings"))?,
            position: embedding(cfg.max_position_embeddings, h, emb.pp("position_embeddings"))?,
            token_type: embedding(cfg.type_vocab_size, h, emb.pp("token_type_embeddings"))?,
            norm: layer_norm(h, cfg.layer_norm_eps, emb.pp("LayerNorm"))?,
        };
        let layers_vb = vb.pp("encoder").pp("layer");
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| Layer::load(cfg, layers_vb.pp(i)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { embeddings, layers, max_positions: cfg.max_position_embeddings })
    }

    /// Hidden states, (batch, seq, hidden), for token ids and attention mask
    /// (both (batch, seq); the mask is 1 for real tokens and 0 for padding).
    pub fn forward(&self, input_ids: &Tensor, token_type_ids: &Tensor, attention_mask: &Tensor) -> Result<Tensor> {
        let (_, s) = input_ids.dims2()?;
        if s > self.max_positions {
            candle_core::bail!("sequence of {s} tokens exceeds the model's {} positions", self.max_positions);
        }
        let device: &Device = input_ids.device();
        let positions = Tensor::arange(0u32, s as u32, device)?.unsqueeze(0)?;
        let e = &self.embeddings;
        let x = e
            .word
            .forward(input_ids)?
            .broadcast_add(&e.position.forward(&positions)?)?
            .broadcast_add(&e.token_type.forward(token_type_ids)?)?;
        let mut x = e.norm.forward(&x)?;

        // 1 for tokens to attend to becomes 0; 0 for padding becomes -1e9, which
        // softmax turns into weights of exactly zero.
        let (b, _) = attention_mask.dims2()?;
        let mask = attention_mask
            .to_dtype(DType::F32)?
            .affine(1e9, -1e9)?
            .reshape((b, 1, 1, s))?;
        for layer in &self.layers {
            x = layer.forward(&x, &mask)?;
        }
        Ok(x)
    }
}
