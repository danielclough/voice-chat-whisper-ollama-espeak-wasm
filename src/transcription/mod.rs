#[cfg(feature = "accelerate")]
extern crate accelerate_src;

#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

use anyhow::{Error as E, Result};
use candle::{Device, IndexOp, Tensor};
use candle_nn::{
    ops::{log_softmax, softmax},
    VarBuilder,
};
use hf_hub::{api::sync::Api, Repo, RepoType};
use rand::distr::weighted::WeightedIndex;
use rand::distr::Distribution;
use rand::SeedableRng;
use tokenizers::Tokenizer;

mod multilingual;

use candle_transformers::models::whisper::{self as m, audio, Config};
use crate::config::TranscriptionConfig;

pub enum Model {
    Normal(m::model::Whisper),
    Quantized(m::quantized_model::Whisper),
}

// Maybe we should use some traits rather than doing the dispatch for all these.
impl Model {
    pub fn config(&self) -> &Config {
        match self {
            Self::Normal(m) => &m.config,
            Self::Quantized(m) => &m.config,
        }
    }

    pub fn encoder_forward(&mut self, x: &Tensor, flush: bool) -> candle::Result<Tensor> {
        match self {
            Self::Normal(m) => m.encoder.forward(x, flush),
            Self::Quantized(m) => m.encoder.forward(x, flush),
        }
    }

    pub fn decoder_forward(
        &mut self,
        x: &Tensor,
        xa: &Tensor,
        flush: bool,
    ) -> candle::Result<Tensor> {
        match self {
            Self::Normal(m) => m.decoder.forward(x, xa, flush),
            Self::Quantized(m) => m.decoder.forward(x, xa, flush),
        }
    }

    pub fn decoder_final_linear(&self, x: &Tensor) -> candle::Result<Tensor> {
        match self {
            Self::Normal(m) => m.decoder.final_linear(x),
            Self::Quantized(m) => m.decoder.final_linear(x),
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct DecodingResult {
    tokens: Vec<u32>,
    text: String,
    avg_logprob: f64,
    no_speech_prob: f64,
    temperature: f64,
    compression_ratio: f64,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct Segment {
    start: f64,
    duration: f64,
    dr: DecodingResult,
}

#[derive(Debug, Clone)]
struct TranscriptionSegment {
    start: f64,
    duration: f64,
    text: String,
}

#[derive(Debug, Clone)]
struct TranscriptionResult {
    segments: Vec<TranscriptionSegment>,
}

struct Decoder {
    model: Model,
    rng: rand::rngs::StdRng,
    task: Option<Task>,
    timestamps: bool,
    max_initial_timestamp_index: Option<u32>,
    verbose: bool,
    tokenizer: Tokenizer,
    suppress_tokens: Tensor,
    sot_token: u32,
    transcribe_token: u32,
    translate_token: u32,
    eot_token: u32,
    no_speech_token: u32,
    no_timestamps_token: u32,
    language_token: Option<u32>,
}

impl Decoder {
    #[allow(clippy::too_many_arguments)]
    fn new(
        model: Model,
        tokenizer: Tokenizer,
        seed: u64,
        device: &Device,
        language_token: Option<u32>,
        task: Option<Task>,
        timestamps: bool,
        max_initial_timestamp_index: Option<u32>,
        verbose: bool,
    ) -> Result<Self> {
        let no_timestamps_token = token_id(&tokenizer, m::NO_TIMESTAMPS_TOKEN)?;
        // Suppress the notimestamps token when in timestamps mode.
        // https://github.com/openai/whisper/blob/e8622f9afc4eba139bf796c210f5c01081000472/whisper/decoding.py#L452
        let suppress_tokens: Vec<f32> = (0..model.config().vocab_size as u32)
            .map(|i| {
                if model.config().suppress_tokens.contains(&i)
                    || timestamps && i == no_timestamps_token
                {
                    f32::NEG_INFINITY
                } else {
                    0f32
                }
            })
            .collect();
        let suppress_tokens = Tensor::new(suppress_tokens.as_slice(), device)?;
        let sot_token = token_id(&tokenizer, m::SOT_TOKEN)?;
        let transcribe_token = token_id(&tokenizer, m::TRANSCRIBE_TOKEN)?;
        let translate_token = token_id(&tokenizer, m::TRANSLATE_TOKEN)?;
        let eot_token = token_id(&tokenizer, m::EOT_TOKEN)?;
        let no_speech_token = m::NO_SPEECH_TOKENS
            .iter()
            .find_map(|token| token_id(&tokenizer, token).ok());
        let no_speech_token = match no_speech_token {
            None => anyhow::bail!("unable to find any non-speech token"),
            Some(n) => n,
        };
        Ok(Self {
            model,
            rng: rand::rngs::StdRng::seed_from_u64(seed),
            tokenizer,
            task,
            timestamps,
            max_initial_timestamp_index,
            verbose,
            suppress_tokens,
            sot_token,
            transcribe_token,
            translate_token,
            eot_token,
            no_speech_token,
            language_token,
            no_timestamps_token,
        })
    }

    fn decode(&mut self, mel: &Tensor, t: f64) -> Result<DecodingResult> {
        let audio_features = self.model.encoder_forward(mel, true)?;
        if self.verbose {
            println!("audio features: {:?}", audio_features.dims());
        }
        let sample_len = self.model.config().max_target_positions / 2;
        let mut sum_logprob = 0f64;
        let mut no_speech_prob = f64::NAN;
        let mut tokens = vec![self.sot_token];
        if let Some(language_token) = self.language_token {
            tokens.push(language_token);
        }
        match self.task {
            None | Some(Task::Transcribe) => tokens.push(self.transcribe_token),
            Some(Task::Translate) => tokens.push(self.translate_token),
        }
        if !self.timestamps {
            tokens.push(self.no_timestamps_token);
        }
        for i in 0..sample_len {
            let tokens_t = Tensor::new(tokens.as_slice(), mel.device())?;

            // The model expects a batch dim but this inference loop does not handle
            // it so we add it at this point.
            let tokens_t = tokens_t.unsqueeze(0)?;
            let ys = self
                .model
                .decoder_forward(&tokens_t, &audio_features, i == 0)?;

            // Extract the no speech probability on the first iteration by looking at the first
            // token logits and the probability for the according token.
            if i == 0 {
                let logits = self.model.decoder_final_linear(&ys.i(..1)?)?.i(0)?.i(0)?;
                no_speech_prob = softmax(&logits, 0)?
                    .i(self.no_speech_token as usize)?
                    .to_scalar::<f32>()? as f64;
            }

            let (_, seq_len, _) = ys.dims3()?;
            let logits = self
                .model
                .decoder_final_linear(&ys.i((..1, seq_len - 1..))?)?
                .i(0)?
                .i(0)?;

            // Apply timestamp rules when timestamps are enabled
            let logits = if self.timestamps {
                self.apply_timestamp_rules(&logits, &tokens)?
            } else {
                logits
            };

            let logits = logits.broadcast_add(&self.suppress_tokens)?;
            let next_token = if t > 0f64 {
                let prs = softmax(&(&logits / t)?, 0)?;
                let logits_v: Vec<f32> = prs.to_vec1()?;
                let distr = WeightedIndex::new(&logits_v)?;
                distr.sample(&mut self.rng) as u32
            } else {
                let logits_v: Vec<f32> = logits.to_vec1()?;
                logits_v
                    .iter()
                    .enumerate()
                    .max_by(|(_, u), (_, v)| u.total_cmp(v))
                    .map(|(i, _)| i as u32)
                    .unwrap()
            };
            tokens.push(next_token);
            let prob = softmax(&logits, candle::D::Minus1)?
                .i(next_token as usize)?
                .to_scalar::<f32>()? as f64;
            if next_token == self.eot_token
                || tokens.len() > self.model.config().max_target_positions
            {
                break;
            }
            sum_logprob += prob.ln();
        }
        let text = self.tokenizer.decode(&tokens, true).map_err(E::msg)?;
        let avg_logprob = sum_logprob / tokens.len() as f64;

        Ok(DecodingResult {
            tokens,
            text,
            avg_logprob,
            no_speech_prob,
            temperature: t,
            compression_ratio: f64::NAN,
        })
    }

    fn decode_with_fallback(&mut self, segment: &Tensor) -> Result<DecodingResult> {
        for (i, &t) in m::TEMPERATURES.iter().enumerate() {
            let dr: Result<DecodingResult> = self.decode(segment, t);
            if i == m::TEMPERATURES.len() - 1 {
                return dr;
            }
            // On errors, we try again with a different temperature.
            match dr {
                Ok(dr) => {
                    let needs_fallback = dr.compression_ratio > m::COMPRESSION_RATIO_THRESHOLD
                        || dr.avg_logprob < m::LOGPROB_THRESHOLD;
                    if !needs_fallback || dr.no_speech_prob > m::NO_SPEECH_THRESHOLD {
                        return Ok(dr);
                    }
                }
                Err(err) => {
                    println!("Error running at {t}: {err}")
                }
            }
        }
        unreachable!()
    }

    fn apply_timestamp_rules(&self, input_logits: &Tensor, tokens: &[u32]) -> Result<Tensor> {
        let device = input_logits.device().clone();
        let timestamp_begin = self.no_timestamps_token + 1;
        let vocab_size = self.model.config().vocab_size as u32;

        // ========== SETUP: Extract sampled tokens for analysis ==========
        let sample_begin = if self.language_token.is_some() { 3 } else { 2 };
        let sampled_tokens = if tokens.len() > sample_begin {
            &tokens[sample_begin..]
        } else {
            &[]
        };

        let mut masks = Vec::new();
        // Pre-allocate reusable mask buffer to avoid repeated allocations
        let mut mask_buffer = vec![0.0f32; vocab_size as usize];

        // ========== RULE 1: Timestamp pairing constraints ==========
        // Timestamps must come in pairs, except directly before EOT
        if !sampled_tokens.is_empty() {
            let last_was_timestamp = sampled_tokens
                .last()
                .map(|&t| t >= timestamp_begin)
                .unwrap_or(false);

            let penultimate_was_timestamp = if sampled_tokens.len() >= 2 {
                sampled_tokens[sampled_tokens.len() - 2] >= timestamp_begin
            } else {
                false
            };

            if last_was_timestamp {
                if penultimate_was_timestamp {
                    // Has to be non-timestamp - suppress timestamp tokens
                    for i in 0..vocab_size {
                        mask_buffer[i as usize] = if i >= timestamp_begin {
                            f32::NEG_INFINITY
                        } else {
                            0.0
                        };
                    }
                    masks.push(Tensor::new(mask_buffer.as_slice(), &device)?);
                } else {
                    // Cannot be normal text tokens - suppress everything before EOT
                    for i in 0..vocab_size {
                        mask_buffer[i as usize] = if i < self.eot_token {
                            f32::NEG_INFINITY
                        } else {
                            0.0
                        };
                    }
                    masks.push(Tensor::new(mask_buffer.as_slice(), &device)?);
                }
            }

            // ========== RULE 2: Non-decreasing timestamp constraint ==========
            // Timestamps shouldn't decrease; forbid timestamp tokens smaller than the last
            let timestamp_tokens: Vec<u32> = sampled_tokens
                .iter()
                .filter(|&&t| t >= timestamp_begin)
                .cloned()
                .collect();

            if !timestamp_tokens.is_empty() {
                let timestamp_last = if last_was_timestamp && !penultimate_was_timestamp {
                    *timestamp_tokens.last().unwrap()
                } else {
                    timestamp_tokens.last().unwrap() + 1
                };

                for i in 0..vocab_size {
                    mask_buffer[i as usize] = if i >= timestamp_begin && i < timestamp_last {
                        f32::NEG_INFINITY
                    } else {
                        0.0
                    };
                }
                masks.push(Tensor::new(mask_buffer.as_slice(), &device)?);
            }
        }

        // ========== RULE 3: Force initial timestamp ==========
        // At the beginning, suppress generating non-timestamp tokens
        if tokens.len() == sample_begin {
            for i in 0..vocab_size {
                mask_buffer[i as usize] = if i < timestamp_begin {
                    f32::NEG_INFINITY
                } else {
                    0.0
                };
            }
            masks.push(Tensor::new(mask_buffer.as_slice(), &device)?);

            // Apply the max_initial_timestamp constraint
            if let Some(max_initial_timestamp_index) = self.max_initial_timestamp_index {
                let last_allowed = timestamp_begin + max_initial_timestamp_index;
                if last_allowed < vocab_size {
                    for i in 0..vocab_size {
                        mask_buffer[i as usize] = if i > last_allowed {
                            f32::NEG_INFINITY
                        } else {
                            0.0
                        };
                    }
                    masks.push(Tensor::new(mask_buffer.as_slice(), &device)?);
                }
            }
        }

        // ========== APPLY MASKS: Apply all constraint masks ==========
        let mut logits = input_logits.clone();
        for mask in masks {
            logits = logits.broadcast_add(&mask)?;
        }

        // ========== RULE 4: Probability-based timestamp preference ==========
        // If sum of probability over timestamps is above any other token, sample timestamp
        let log_probs = log_softmax(&logits, 0)?;

        // Extract timestamp and text log probabilities
        let timestamp_log_probs = log_probs.narrow(
            0,
            timestamp_begin as usize,
            vocab_size as usize - timestamp_begin as usize,
        )?;

        let text_log_probs = log_probs.narrow(0, 0, timestamp_begin as usize)?;

        // Implement logsumexp for timestamp tokens (numerically stable)
        let timestamp_logprob = {
            let max_val = timestamp_log_probs.max(0)?;
            let shifted = timestamp_log_probs.broadcast_sub(&max_val)?;
            let exp_shifted = shifted.exp()?;
            let sum_exp = exp_shifted.sum(0)?;
            let log_sum = sum_exp.log()?;
            max_val.broadcast_add(&log_sum)?.to_scalar::<f32>()?
        };

        // Get max text token log probability
        let max_text_token_logprob: f32 = text_log_probs.max(0)?.to_scalar::<f32>()?;

        // Compare in log space
        if timestamp_logprob > max_text_token_logprob {
            // Only consider timestamp tokens
            for i in 0..vocab_size {
                mask_buffer[i as usize] = if i < timestamp_begin {
                    f32::NEG_INFINITY
                } else {
                    0.0
                };
            }
            let mask_tensor = Tensor::new(mask_buffer.as_slice(), &device)?;
            logits = logits.broadcast_add(&mask_tensor)?;
        }

        Ok(logits)
    }

    fn run(&mut self, mel: &Tensor) -> Result<TranscriptionResult> {
        let (_, _, content_frames) = mel.dims3()?;
        let mut seek = 0;
        let mut transcription_segments = vec![];
        while seek < content_frames {
            let start = std::time::Instant::now();
            let time_offset = (seek * m::HOP_LENGTH) as f64 / m::SAMPLE_RATE as f64;
            let segment_size = usize::min(content_frames - seek, m::N_FRAMES);
            let mel_segment = mel.narrow(2, seek, segment_size)?;
            let segment_duration = (segment_size * m::HOP_LENGTH) as f64 / m::SAMPLE_RATE as f64;
            let dr = self.decode_with_fallback(&mel_segment)?;
            seek += segment_size;
            if dr.no_speech_prob > m::NO_SPEECH_THRESHOLD && dr.avg_logprob < m::LOGPROB_THRESHOLD {
                println!("no speech detected, skipping {seek} {dr:?}");
                continue;
            }
            let segment = Segment {
                start: time_offset,
                duration: segment_duration,
                dr,
            };
            if self.timestamps {
                println!(
                    "{:.1}s -- {:.1}s",
                    segment.start,
                    segment.start + segment.duration,
                );
                let mut tokens_to_decode = vec![];
                let mut prev_timestamp_s = 0f32;
                for &token in segment.dr.tokens.iter() {
                    if token == self.sot_token || token == self.eot_token {
                        continue;
                    }
                    // The no_timestamp_token is the last before the timestamp ones.
                    if token > self.no_timestamps_token {
                        let timestamp_s = (token - self.no_timestamps_token + 1) as f32 / 50.;
                        if !tokens_to_decode.is_empty() {
                            let text = self
                                .tokenizer
                                .decode(&tokens_to_decode, true)
                                .map_err(E::msg)?;
                            println!("  {:.1}s-{:.1}s: {}", prev_timestamp_s, timestamp_s, text);

                            // Collect the extracted speech text
                            if !text.trim().is_empty() {
                                transcription_segments.push(TranscriptionSegment {
                                    start: segment.start + prev_timestamp_s as f64,
                                    duration: (timestamp_s - prev_timestamp_s) as f64,
                                    text: text.trim().to_string(),
                                });
                            }
                            tokens_to_decode.clear()
                        }
                        prev_timestamp_s = timestamp_s;
                    } else {
                        tokens_to_decode.push(token)
                    }
                }
                if !tokens_to_decode.is_empty() {
                    let text = self
                        .tokenizer
                        .decode(&tokens_to_decode, true)
                        .map_err(E::msg)?;
                    if !text.trim().is_empty() {
                        println!("  {:.1}s-...: {}", prev_timestamp_s, text);

                        // Collect the final speech text segment
                        transcription_segments.push(TranscriptionSegment {
                            start: segment.start + prev_timestamp_s as f64,
                            duration: segment.duration - prev_timestamp_s as f64,
                            text: text.trim().to_string(),
                        });
                    }
                    tokens_to_decode.clear()
                }
            } else {
                println!(
                    "{:.1}s -- {:.1}s: {}",
                    segment.start,
                    segment.start + segment.duration,
                    segment.dr.text,
                );

                // For non-timestamp mode, use the raw text (but clean it)
                let clean_text = segment.dr.text.trim();
                if !clean_text.is_empty() {
                    transcription_segments.push(TranscriptionSegment {
                        start: segment.start,
                        duration: segment.duration,
                        text: clean_text.to_string(),
                    });
                }
            }
            if self.verbose {
                println!("{seek}: {segment:?}, in {:?}", start.elapsed());
            }
        }
        Ok(TranscriptionResult {
            segments: transcription_segments,
        })
    }
}

pub fn token_id(tokenizer: &Tokenizer, token: &str) -> candle::Result<u32> {
    match tokenizer.token_to_id(token) {
        None => candle::bail!("no token-id for {token}"),
        Some(id) => Ok(id),
    }
}

#[derive(Clone, Copy, Debug)]
enum Task {
    Transcribe,
    Translate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WhichModel {
    Tiny,
    TinyEn,
    Base,
    BaseEn,
    Small,
    SmallEn,
    Medium,
    MediumEn,
    Large,
    LargeV2,
    LargeV3,
    LargeV3Turbo,
    DistilMediumEn,
    DistilLargeV2,
    DistilLargeV3,
}

impl WhichModel {
    fn is_multilingual(&self) -> bool {
        match self {
            Self::Tiny
            | Self::Base
            | Self::Small
            | Self::Medium
            | Self::Large
            | Self::LargeV2
            | Self::LargeV3
            | Self::LargeV3Turbo
            | Self::DistilLargeV2
            | Self::DistilLargeV3 => true,
            Self::TinyEn | Self::BaseEn | Self::SmallEn | Self::MediumEn | Self::DistilMediumEn => {
                false
            }
        }
    }

    fn model_and_revision(&self) -> (&'static str, &'static str) {
        match self {
            Self::Tiny => ("openai/whisper-tiny", "main"),
            Self::TinyEn => ("openai/whisper-tiny.en", "refs/pr/15"),
            Self::Base => ("openai/whisper-base", "refs/pr/22"),
            Self::BaseEn => ("openai/whisper-base.en", "refs/pr/13"),
            Self::Small => ("openai/whisper-small", "main"),
            Self::SmallEn => ("openai/whisper-small.en", "refs/pr/10"),
            Self::Medium => ("openai/whisper-medium", "main"),
            Self::MediumEn => ("openai/whisper-medium.en", "main"),
            Self::Large => ("openai/whisper-large", "refs/pr/36"),
            Self::LargeV2 => ("openai/whisper-large-v2", "refs/pr/57"),
            Self::LargeV3 => ("openai/whisper-large-v3", "main"),
            Self::LargeV3Turbo => ("openai/whisper-large-v3-turbo", "main"),
            Self::DistilMediumEn => ("distil-whisper/distil-medium.en", "main"),
            Self::DistilLargeV2 => ("distil-whisper/distil-large-v2", "main"),
            Self::DistilLargeV3 => ("distil-whisper/distil-large-v3", "main"),
        }
    }
}


pub struct Transcriber {
    model: WhichModel,
    seed: u64,
    timestamps: bool,
    quantized: bool,
    verbose: bool,
    debug_save_wav: bool,
    config: TranscriptionConfig,
}

impl Transcriber {
    pub async fn new_with_config(config: &TranscriptionConfig) -> Result<Self, anyhow::Error> {
        // Create debug directory with all parent directories
        let debug_dir = std::path::Path::new("static/audio/debug");
        tokio::fs::create_dir_all(debug_dir)
            .await
            .map_err(|e| anyhow::anyhow!("Failed to create debug directory '{}': {}", debug_dir.display(), e))?;

        // Verify directory was created successfully
        if !debug_dir.exists() {
            anyhow::bail!("Debug directory '{}' was not created successfully", debug_dir.display());
        }

        // Parse model from config
        let model = match config.model_repo.as_str() {
            "openai/whisper-tiny" => WhichModel::Tiny,
            "openai/whisper-base" => WhichModel::Base,
            "openai/whisper-small" => WhichModel::Small,
            "openai/whisper-medium" => WhichModel::Medium,
            "openai/whisper-large" => WhichModel::Large,
            "openai/whisper-large-v2" => WhichModel::LargeV2,
            "openai/whisper-large-v3" => WhichModel::LargeV3,
            _ => WhichModel::Tiny, // Default fallback
        };

        Ok(Self {
            model,
            seed: 299792458,
            timestamps: true,
            quantized: config.quantized,
            verbose: false,
            debug_save_wav: true,
            config: config.clone(),
        })
    }

    pub async fn new_with_model(model: WhichModel, quantized: bool) -> Result<Self, anyhow::Error> {
        // Create debug directory with all parent directories
        let debug_dir = std::path::Path::new("static/audio/debug");
        tokio::fs::create_dir_all(debug_dir)
            .await
            .map_err(|e| anyhow::anyhow!("Failed to create debug directory '{}': {}", debug_dir.display(), e))?;

        // Verify directory was created successfully
        if !debug_dir.exists() {
            anyhow::bail!("Debug directory '{}' was not created successfully", debug_dir.display());
        }

        Ok(Self {
            model,
            seed: 299792458,
            timestamps: true,
            quantized,
            verbose: false,
            debug_save_wav: false,
            config: crate::config::TranscriptionConfig::default(),
        })
    }

    pub async fn transcribe_file<P: AsRef<std::path::Path>>(&self, input_path: P) -> Result<String, anyhow::Error> {
        let path = input_path.as_ref();

        // Check file exists and is readable
        if !path.exists() {
            anyhow::bail!("Audio file does not exist: {}", path.display());
        }

        if !path.is_file() {
            anyhow::bail!("Path is not a file: {}", path.display());
        }

        let metadata = std::fs::metadata(path)
            .map_err(|e| anyhow::anyhow!("Cannot read file metadata for {}: {}", path.display(), e))?;

        if metadata.len() == 0 {
            anyhow::bail!("Audio file is empty: {}", path.display());
        }

        println!("Transcribing file: {} ({} bytes)", path.display(), metadata.len());

        // Convert audio to WAV format if needed
        let processed_path = self.convert_audio_to_wav(path).await
            .map_err(|e| anyhow::anyhow!("Audio conversion failed for {}: {}", path.display(), e))?;

        let result = self.transcribe_internal(Some(processed_path.clone())).await
            .or_else(|e| {
                println!("Primary transcription failed: {}", e);
                if !self.quantized {
                    println!("Falling back to quantized model...");
                    let fallback_transcriber = Self {
                        model: WhichModel::Tiny,
                        seed: self.seed,
                        timestamps: self.timestamps,
                        quantized: true,
                        verbose: self.verbose,
                        debug_save_wav: self.debug_save_wav,
                        config: self.config.clone(),
                    };
                    tokio::task::block_in_place(|| {
                        tokio::runtime::Handle::current().block_on(
                            fallback_transcriber.transcribe_internal(Some(path.to_path_buf()))
                        )
                    })
                } else {
                    Err(e)
                }
            })
            .map_err(|e| anyhow::anyhow!("Transcription failed for {}: {}", path.display(), e))?;

        if result.segments.is_empty() {
            return Ok("".to_string());
        }

        // Concatenate all text from transcription segments
        let text = result.segments
            .into_iter()
            .map(|segment| segment.text)
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join(" ");

        // Clean up temporary converted file if it's different from original and not in debug mode
        if processed_path != path && !self.debug_save_wav {
            if let Err(e) = tokio::fs::remove_file(&processed_path).await {
                println!("Warning: Failed to clean up temporary file {}: {}", processed_path.display(), e);
            }
        } else if self.debug_save_wav {
            println!("DEBUG: Keeping converted WAV file at {} for inspection", processed_path.display());
        }

        println!("Transcription completed: {} characters", text.len());
        Ok(text)
    }

    async fn convert_audio_to_wav(&self, input_path: &std::path::Path) -> Result<std::path::PathBuf, anyhow::Error> {
        // Detect audio format
        let format = self.detect_audio_format(input_path).await?;

        match format.as_str() {
            "wav" => {
                // Already WAV, no conversion needed
                Ok(input_path.to_path_buf())
            }
            "webm" | "mp3" | "m4a" | "ogg" | "flac" => {
                // Need to convert to WAV
                self.convert_with_ffmpeg(input_path, &format).await
            }
            _ => {
                anyhow::bail!("Unsupported audio format: {}", format)
            }
        }
    }

    async fn detect_audio_format(&self, input_path: &std::path::Path) -> Result<String, anyhow::Error> {
        // Read more bytes for better format detection
        let mut file = tokio::fs::File::open(input_path).await
            .map_err(|e| anyhow::anyhow!("Cannot open file for format detection: {}", e))?;

        let mut buffer = vec![0u8; 32]; // Read more bytes for better detection
        use tokio::io::AsyncReadExt;
        let bytes_read = file.read(&mut buffer).await
            .map_err(|e| anyhow::anyhow!("Cannot read file for format detection: {}", e))?;

        if bytes_read < 4 {
            anyhow::bail!("File too small to determine format (only {} bytes)", bytes_read);
        }

        // Log hex dump for debugging
        if self.debug_save_wav {
            let hex_dump = buffer[..bytes_read]
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    if i % 8 == 0 && i > 0 { format!("\n{:04X}: {:02X}", i, b) } else { format!(" {:02X}", b) }
                })
                .collect::<String>();
            println!("DEBUG: File header hex dump (first {} bytes):{}", bytes_read, hex_dump);
        }

        // Check magic bytes for different formats with detailed logging
        if buffer.starts_with(b"RIFF") && bytes_read >= 12 && &buffer[8..12] == b"WAVE" {
            if self.debug_save_wav {
                println!("DEBUG: Detected WAV format (RIFF + WAVE headers found)");
            }
            Ok("wav".to_string())
        } else if buffer.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) { // EBML header for WebM
            if self.debug_save_wav {
                println!("DEBUG: Detected WebM format (EBML header 0x1A45DFA3 found)");

                // Look for WebM-specific elements
                if bytes_read >= 20 {
                    let webm_search = buffer.windows(4).position(|window| window == b"webm");
                    if let Some(pos) = webm_search {
                        println!("DEBUG: Found 'webm' identifier at byte position {}", pos);
                    } else {
                        println!("DEBUG: EBML header found but no 'webm' identifier in first {} bytes", bytes_read);
                    }
                }
            }
            Ok("webm".to_string())
        } else if buffer.starts_with(b"ID3") || buffer.starts_with(&[0xFF, 0xFB]) || buffer.starts_with(&[0xFF, 0xF3]) || buffer.starts_with(&[0xFF, 0xF2]) {
            if self.debug_save_wav {
                println!("DEBUG: Detected MP3 format");
            }
            Ok("mp3".to_string())
        } else if buffer.starts_with(b"fLaC") {
            if self.debug_save_wav {
                println!("DEBUG: Detected FLAC format");
            }
            Ok("flac".to_string())
        } else if buffer.starts_with(b"OggS") {
            if self.debug_save_wav {
                println!("DEBUG: Detected OGG format");
            }
            Ok("ogg".to_string())
        } else {
            if self.debug_save_wav {
                println!("DEBUG: No magic bytes matched, falling back to file extension");
                println!("DEBUG: First 4 bytes: {:02X} {:02X} {:02X} {:02X}",
                         buffer[0], buffer[1], buffer[2], buffer[3]);
            }

            // Fall back to file extension
            match input_path.extension().and_then(|ext| ext.to_str()) {
                Some("wav") => {
                    if self.debug_save_wav {
                        println!("DEBUG: Using WAV format based on file extension");
                    }
                    Ok("wav".to_string())
                }
                Some("webm") => {
                    if self.debug_save_wav {
                        println!("DEBUG: Using WebM format based on file extension (no valid EBML header found!)");
                    }
                    Ok("webm".to_string())
                }
                Some("mp3") => Ok("mp3".to_string()),
                Some("m4a") => Ok("m4a".to_string()),
                Some("ogg") => Ok("ogg".to_string()),
                Some("flac") => Ok("flac".to_string()),
                _ => {
                    if self.debug_save_wav {
                        println!("DEBUG: Unknown format - no matching magic bytes or file extension");
                    }
                    anyhow::bail!("Cannot determine audio format from file content or extension. First 4 bytes: {:02X} {:02X} {:02X} {:02X}",
                                  buffer[0], buffer[1], buffer[2], buffer[3])
                }
            }
        }
    }

    async fn convert_with_ffmpeg(&self, input_path: &std::path::Path, _format: &str) -> Result<std::path::PathBuf, anyhow::Error> {
        // Check if FFmpeg is available
        let ffmpeg_available = tokio::process::Command::new("ffmpeg")
            .args(&["-version"])
            .output()
            .await
            .map(|output| output.status.success())
            .unwrap_or(false);

        if !ffmpeg_available {
            anyhow::bail!("FFmpeg is not available. Please install FFmpeg to support WebM and other audio formats.");
        }

        // Create output file - use debug directory if debug mode enabled
        let output_path = if self.debug_save_wav {
            let timestamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_secs();
            std::path::PathBuf::from(format!("static/audio/debug/converted_{}.wav", timestamp))
        } else {
            let temp_dir = std::env::temp_dir();
            temp_dir.join(format!("whisper_convert_{}.wav", uuid::Uuid::new_v4()))
        };

        println!("Converting audio to WAV: {} -> {}", input_path.display(), output_path.display());
        if self.debug_save_wav {
            println!("DEBUG: Saving converted WAV to {} for inspection", output_path.display());

            // Run ffprobe to analyze the input file first
            println!("DEBUG: Analyzing input file with ffprobe...");
            let probe_result = tokio::process::Command::new("ffprobe")
                .args(&[
                    "-v", "verbose",
                    "-show_format",
                    "-show_streams",
                    input_path.to_str().unwrap()
                ])
                .output()
                .await;

            match probe_result {
                Ok(probe_output) => {
                    let probe_stdout = String::from_utf8_lossy(&probe_output.stdout);
                    let probe_stderr = String::from_utf8_lossy(&probe_output.stderr);
                    println!("DEBUG: ffprobe stdout:\n{}", probe_stdout);
                    println!("DEBUG: ffprobe stderr:\n{}", probe_stderr);

                    if !probe_output.status.success() {
                        println!("DEBUG: ffprobe failed to analyze input file!");
                    }
                }
                Err(e) => {
                    println!("DEBUG: Failed to run ffprobe: {}", e);
                }
            }
        }

        // Run FFmpeg conversion with additional audio analysis
        let output = tokio::process::Command::new("ffmpeg")
            .args(&[
                "-i", input_path.to_str().unwrap(),
                "-ar", "16000",  // 16kHz sample rate required by Whisper
                "-ac", "1",      // Mono
                "-c:a", "pcm_s16le", // 16-bit PCM
                "-f", "wav",
                "-af", "volume=2.0", // Amplify audio by 2x to help with low volume
                output_path.to_str().unwrap(),
                "-y"             // Overwrite output file
            ])
            .output()
            .await
            .map_err(|e| anyhow::anyhow!("Failed to run FFmpeg: {}", e))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            anyhow::bail!("FFmpeg conversion failed: {}", stderr);
        } else if self.debug_save_wav {
            // Log FFmpeg output for debugging
            let stderr = String::from_utf8_lossy(&output.stderr);
            println!("DEBUG: FFmpeg conversion output:\n{}", stderr);
        }

        // Verify the output file was created
        if !output_path.exists() {
            anyhow::bail!("FFmpeg conversion completed but output file was not created");
        }

        // Log audio file characteristics for debugging
        let metadata = std::fs::metadata(&output_path)
            .map_err(|e| anyhow::anyhow!("Cannot read converted file metadata: {}", e))?;

        println!("Audio conversion successful: {}", output_path.display());
        println!("Converted file size: {} bytes", metadata.len());

        if self.debug_save_wav {
            // Run ffprobe on the output file to verify conversion
            println!("DEBUG: Analyzing converted output file with ffprobe...");
            let output_probe_result = tokio::process::Command::new("ffprobe")
                .args(&[
                    "-v", "quiet",
                    "-show_format",
                    "-show_streams",
                    "-print_format", "json",
                    output_path.to_str().unwrap()
                ])
                .output()
                .await;

            match output_probe_result {
                Ok(output_probe) => {
                    let output_probe_stdout = String::from_utf8_lossy(&output_probe.stdout);
                    println!("DEBUG: Converted file analysis:\n{}", output_probe_stdout);
                }
                Err(e) => {
                    println!("DEBUG: Failed to analyze converted file: {}", e);
                }
            }

            // Run additional FFmpeg analysis for debugging
            println!("DEBUG: Analyzing converted audio volume...");
            let analysis = tokio::process::Command::new("ffmpeg")
                .args(&[
                    "-i", output_path.to_str().unwrap(),
                    "-af", "volumedetect",
                    "-f", "null",
                    "-"
                ])
                .output()
                .await;

            match analysis {
                Ok(analysis_output) => {
                    let analysis_stderr = String::from_utf8_lossy(&analysis_output.stderr);
                    println!("DEBUG: Volume analysis:\n{}", analysis_stderr);
                }
                Err(e) => {
                    println!("DEBUG: Failed to analyze audio volume: {}", e);
                }
            }
        }

        Ok(output_path)
    }

    async fn transcribe_internal(&self, input_path: Option<std::path::PathBuf>) -> Result<TranscriptionResult, anyhow::Error> {
        let tracing: bool = false;
        let input: Option<std::path::PathBuf> = input_path;
        let task: Option<Task> = None;
        let max_initial_timestamp_index: Option<u32> = None;
        let language: Option<String> = None;

    use tracing_chrome::ChromeLayerBuilder;
    use tracing_subscriber::prelude::*;

    let _guard = if tracing {
        let (chrome_layer, guard) = ChromeLayerBuilder::new().build();
        tracing_subscriber::registry().with(chrome_layer).init();
        Some(guard)
    } else {
        None
    };
        println!("Initializing transcription with model: {:?}, quantized: {}", self.model, self.quantized);

        let device = candle_examples::device(false)
            .map_err(|e| anyhow::anyhow!("Failed to initialize device: {}", e))?;

        let (default_model, default_revision) = if self.quantized {
            ("lmz/candle-whisper", "main")
        } else {
            self.model.model_and_revision()
        };
    let default_model = default_model.to_string();
    let default_revision = default_revision.to_string();
    let (model_id, revision) = match (None, None) {
        (Some(model_id), Some(revision)) => (model_id, revision),
        (Some(model_id), None) => (model_id, "main".to_string()),
        (None, Some(revision)) => (default_model, revision),
        (None, None) => (default_model, default_revision),
    };

        let (config_filename, tokenizer_filename, weights_filename, input) = {
            println!("Downloading model files...");
            let api = Api::new()
                .map_err(|e| anyhow::anyhow!("Failed to initialize HuggingFace API: {}", e))?;
            let dataset = api.dataset("Narsil/candle-examples".to_string());
            let repo = api.repo(Repo::with_revision(model_id, RepoType::Model, revision));
        let sample = if let Some(input) = input {
            input
        } else {
            println!("No audio file submitted: Downloading https://huggingface.co/datasets/Narsil/candle_demo/blob/main/samples_jfk.wav");
            dataset.get("samples_jfk.wav")?
        };
            let (config, tokenizer, model) = if self.quantized {
                let ext = match self.model {
                    WhichModel::TinyEn => "tiny-en",
                    WhichModel::Tiny => "tiny",
                    _ => anyhow::bail!("no quantized support for {:?}", self.model),
                };
                (
                    repo.get(&format!("config-{ext}.json"))
                        .map_err(|e| anyhow::anyhow!("Failed to download config: {}", e))?,
                    repo.get(&format!("tokenizer-{ext}.json"))
                        .map_err(|e| anyhow::anyhow!("Failed to download tokenizer: {}", e))?,
                    repo.get(&format!("model-{ext}-q80.gguf"))
                        .map_err(|e| anyhow::anyhow!("Failed to download quantized model: {}", e))?,
                )
            } else {
                (
                    repo.get("config.json")
                        .map_err(|e| anyhow::anyhow!("Failed to download config.json: {}", e))?,
                    repo.get("tokenizer.json")
                        .map_err(|e| anyhow::anyhow!("Failed to download tokenizer.json: {}", e))?,
                    repo.get("model.safetensors")
                        .map_err(|e| anyhow::anyhow!("Failed to download model.safetensors: {}", e))?,
                )
            };
        (config, tokenizer, model, sample)
    };
    let config: Config = serde_json::from_str(&std::fs::read_to_string(config_filename)?)?;
    let tokenizer = Tokenizer::from_file(tokenizer_filename).map_err(E::msg)?;

    let mel_bytes = match config.num_mel_bins {
        80 => include_bytes!("melfilters.bytes").as_slice(),
        128 => include_bytes!("melfilters128.bytes").as_slice(),
        nmel => anyhow::bail!("unexpected num_mel_bins {nmel}"),
    };
    let mut mel_filters = vec![0f32; mel_bytes.len() / 4];
    <byteorder::LittleEndian as byteorder::ByteOrder>::read_f32_into(mel_bytes, &mut mel_filters);

        println!("Loading and decoding audio file...");
        let (pcm_data, sample_rate) = candle_examples::audio::pcm_decode(input)
            .map_err(|e| anyhow::anyhow!("Failed to decode audio file: {}. Make sure the file is a valid audio format (WAV, MP3, etc.)", e))?;

        println!("Audio loaded: {} samples at {} Hz", pcm_data.len(), sample_rate);

        if sample_rate != m::SAMPLE_RATE as u32 {
            anyhow::bail!("Audio file sample rate is {} Hz, but Whisper requires {} Hz. Please resample your audio file.", sample_rate, m::SAMPLE_RATE);
        }

        if pcm_data.is_empty() {
            anyhow::bail!("Audio file contains no audio data");
        }

        println!("PCM data loaded: {} samples", pcm_data.len());
    let mel = audio::pcm_to_mel(&config, &pcm_data, &mel_filters);
    let mel_len = mel.len();
    let mel = Tensor::from_vec(
        mel,
        (1, config.num_mel_bins, mel_len / config.num_mel_bins),
        &device,
    )?;
    println!("loaded mel: {:?}", mel.dims());

        let mut model = if self.quantized {
        let vb = candle_transformers::quantized_var_builder::VarBuilder::from_gguf(
            &weights_filename,
            &device,
        )?;
        Model::Quantized(m::quantized_model::Whisper::load(&vb, config)?)
    } else {
        let vb =
            unsafe { VarBuilder::from_mmaped_safetensors(&[weights_filename], m::DTYPE, &device)? };
        Model::Normal(m::model::Whisper::load(&vb, config)?)
    };

        let language_token = match (self.model.is_multilingual(), language) {
        (true, None) => Some(multilingual::detect_language(&mut model, &tokenizer, &mel)?),
        (false, None) => None,
        (true, Some(language)) => match token_id(&tokenizer, &format!("<|{language}|>")) {
            Ok(token_id) => Some(token_id),
            Err(_) => anyhow::bail!("language {language} is not supported"),
        },
        (false, Some(_)) => {
            anyhow::bail!("a language cannot be set for non-multilingual models")
        }
    };
        let mut dc = Decoder::new(
            model,
            tokenizer,
            self.seed,
            &device,
            language_token,
            task,
            self.timestamps,
            max_initial_timestamp_index,
            self.verbose,
        )?;
        Ok(dc.run(&mel)?)
    }
}

pub fn transcribe() -> Result<Vec<Segment>, anyhow::Error> {
    // Legacy function for backward compatibility
    // Note: This returns empty Vec<Segment> as the new API uses TranscriptionResult
    // This function is kept only for compatibility - use Transcriber::transcribe_file instead
    Ok(vec![])
}