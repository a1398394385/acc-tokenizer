use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::sync::Arc;

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use flate2::read::GzDecoder;
use napi::bindgen_prelude::*;
use napi_derive::napi;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use tiktoken_rs::CoreBPE;
use tokenizers::{EncodeOptions, Tokenizer};

enum Backend {
    Hf(Tokenizer),
    Bpe(CoreBPE),
}

fn count_one(backend: &Backend, text: &str) -> Result<u32> {
    if text.is_empty() {
        return Ok(0);
    }
    match backend {
        Backend::Hf(tokenizer) => {
            let options = EncodeOptions::no_specials();
            let encodings = tokenizer
                .encode(text, &options)
                .wait()
                .map_err(|e| Error::from_reason(format!("hf encode failed: {e}")))?;
            Ok(encodings[0].ids().len() as u32)
        }
        Backend::Bpe(bpe) => Ok(bpe.encode_ordinary(text).len() as u32),
    }
}

pub struct CountBatchTask {
    backend: Arc<Backend>,
    texts: Vec<String>,
}

impl Task for CountBatchTask {
    type Output = Vec<u32>;
    type JsValue = Vec<u32>;

    fn compute(&mut self) -> Result<Self::Output> {
        if self.texts.len() < 16 {
            self.texts
                .iter()
                .map(|t| count_one(&self.backend, t))
                .collect()
        } else {
            self.texts
                .par_iter()
                .map(|t| count_one(&self.backend, t))
                .collect()
        }
    }

    fn resolve(&mut self, _env: Env, output: Self::Output) -> Result<Self::JsValue> {
        Ok(output)
    }
}

#[napi]
pub struct NativeTokenizer {
    backend: Arc<Backend>,
}

#[napi]
impl NativeTokenizer {
    #[napi(factory)]
    pub fn from_hf_gzip(path: String) -> Result<Self> {
        let file = File::open(&path)
            .map_err(|e| Error::from_reason(format!("open {path} failed: {e}")))?;
        let mut decoder = GzDecoder::new(file);
        let mut bytes = Vec::new();
        decoder
            .read_to_end(&mut bytes)
            .map_err(|e| Error::from_reason(format!("gunzip {path} failed: {e}")))?;
        let tokenizer = tokenizers::from_bytes(&bytes)
            .map_err(|e| Error::from_reason(format!("load tokenizer {path} failed: {e}")))?;
        Ok(Self {
            backend: Arc::new(Backend::Hf(tokenizer)),
        })
    }

    #[napi(factory)]
    pub fn from_kimi_gzip(path: String, pat_str: String) -> Result<Self> {
        let file = File::open(&path)
            .map_err(|e| Error::from_reason(format!("open {path} failed: {e}")))?;
        let reader = BufReader::new(GzDecoder::new(file));
        let mut encoder: FxHashMap<Vec<u8>, u32> = FxHashMap::default();
        for line in reader.lines() {
            let line = line.map_err(|e| Error::from_reason(format!("read {path} failed: {e}")))?;
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let b64 = parts.next().unwrap_or("");
            let rank_str = parts.next().unwrap_or("");
            if b64.is_empty() || rank_str.is_empty() {
                continue;
            }
            let token_bytes = BASE64
                .decode(b64)
                .map_err(|e| Error::from_reason(format!("decode base64 in {path}: {e}")))?;
            let rank: u32 = rank_str
                .parse()
                .map_err(|e| Error::from_reason(format!("parse rank in {path}: {e}")))?;
            encoder.insert(token_bytes, rank);
        }
        let bpe = CoreBPE::new(encoder, FxHashMap::default(), &pat_str)
            .map_err(|e| Error::from_reason(format!("init kimi CoreBPE failed: {e}")))?;
        Ok(Self {
            backend: Arc::new(Backend::Bpe(bpe)),
        })
    }

    #[napi(factory)]
    pub fn from_openai(encoding: String) -> Result<Self> {
        let bpe = match encoding.as_str() {
            "o200k_base" => tiktoken_rs::o200k_base(),
            "cl100k_base" => tiktoken_rs::cl100k_base(),
            other => {
                return Err(Error::from_reason(format!(
                    "unsupported openai encoding: {other}"
                )))
            }
        }
        .map_err(|e| Error::from_reason(format!("load {encoding} failed: {e}")))?;
        Ok(Self {
            backend: Arc::new(Backend::Bpe(bpe)),
        })
    }

    #[napi]
    pub fn count_tokens(&self, text: String) -> Result<u32> {
        count_one(&self.backend, &text)
    }

    #[napi]
    pub fn count_tokens_batch_async(&self, texts: Vec<String>) -> AsyncTask<CountBatchTask> {
        AsyncTask::new(CountBatchTask {
            backend: Arc::clone(&self.backend),
            texts,
        })
    }
}
