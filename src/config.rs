use serde::{Deserialize, Serialize};
use std::fs;
use tracing::{info, warn};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Config {
    pub server: ServerConfig,
    pub chat: ChatConfig,
    pub transcription: TranscriptionConfig,
    pub audio: AudioConfig,
    pub storage: StorageConfig,
    pub logging: LoggingConfig,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ServerConfig {
    #[serde(default = "default_server_host")]
    pub host: String,
    #[serde(default = "default_server_port")]
    pub port: u16,
    #[serde(default = "default_cors_enabled")]
    pub cors_enabled: bool,
    #[serde(default = "default_message_max_length")]
    pub message_max_length: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatConfig {
    #[serde(default = "default_chat_model")]
    pub default_model: String,
    #[serde(default = "default_chat_endpoint")]
    pub api_endpoint: String,
    #[serde(default = "default_chat_timeout")]
    pub timeout_seconds: u64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TranscriptionConfig {
    #[serde(default = "default_transcription_model_repo")]
    pub model_repo: String,
    #[serde(default = "default_transcription_device")]
    pub device: String,
    #[serde(default = "default_transcription_language")]
    pub language: String,
    #[serde(default = "default_transcription_beam_size")]
    pub beam_size: usize,
    #[serde(default = "default_transcription_temperature")]
    pub temperature: f32,
    #[serde(default = "default_transcription_quantized")]
    pub quantized: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AudioConfig {
    #[serde(default = "default_audio_max_file_size")]
    pub max_file_size_mb: u64,
    #[serde(default = "default_audio_supported_formats")]
    pub supported_formats: Vec<String>,
    #[serde(default = "default_audio_output_format")]
    pub output_format: String,
    #[serde(default = "default_audio_sample_rate")]
    pub sample_rate: u32,
    #[serde(default = "default_audio_channels")]
    pub channels: u16,
    #[serde(default = "default_audio_pitch")]
    pub pitch: String,
    #[serde(default = "default_audio_amplitude")]
    pub amplitude: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct StorageConfig {
    #[serde(default = "default_storage_temp_dir")]
    pub temp_dir: String,
    #[serde(default = "default_storage_audio_cache_dir")]
    pub audio_cache_dir: String,
    #[serde(default = "default_storage_cleanup_interval")]
    pub cleanup_interval_minutes: u64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LoggingConfig {
    #[serde(default = "default_logging_level")]
    pub level: String,
    #[serde(default = "default_logging_format")]
    pub format: String,
    #[serde(default = "default_logging_chrome_tracing")]
    pub chrome_tracing: bool,
}

// Default value functions
fn default_server_host() -> String { "127.0.0.1".to_string() }
fn default_server_port() -> u16 { 3000 }
fn default_cors_enabled() -> bool { true }
fn default_message_max_length() -> usize { 10000 }

fn default_chat_model() -> String { "gemma3:12b".to_string() }
fn default_chat_endpoint() -> String { "http://localhost:11434".to_string() }
fn default_chat_timeout() -> u64 { 30 }

fn default_transcription_model_repo() -> String { "openai/whisper-tiny".to_string() }
fn default_transcription_device() -> String { "auto".to_string() }
fn default_transcription_language() -> String { "auto".to_string() }
fn default_transcription_beam_size() -> usize { 5 }
fn default_transcription_temperature() -> f32 { 0.0 }
fn default_transcription_quantized() -> bool { false }

fn default_audio_max_file_size() -> u64 { 100 }
fn default_audio_supported_formats() -> Vec<String> {
    vec!["wav".to_string(), "mp3".to_string(), "m4a".to_string(), "flac".to_string()]
}
fn default_audio_output_format() -> String { "wav".to_string() }
fn default_audio_sample_rate() -> u32 { 16000 }
fn default_audio_channels() -> u16 { 1 }
fn default_audio_pitch() -> String { "60".to_string() }
fn default_audio_amplitude() -> String { "100".to_string() }

fn default_storage_temp_dir() -> String { "/tmp".to_string() }
fn default_storage_audio_cache_dir() -> String { "./cache/audio".to_string() }
fn default_storage_cleanup_interval() -> u64 { 60 }

fn default_logging_level() -> String { "info".to_string() }
fn default_logging_format() -> String { "pretty".to_string() }
fn default_logging_chrome_tracing() -> bool { false }

impl Default for TranscriptionConfig {
    fn default() -> Self {
        Self {
            model_repo: default_transcription_model_repo(),
            device: default_transcription_device(),
            language: default_transcription_language(),
            beam_size: default_transcription_beam_size(),
            temperature: default_transcription_temperature(),
            quantized: default_transcription_quantized(),
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            server: ServerConfig {
                host: default_server_host(),
                port: default_server_port(),
                cors_enabled: default_cors_enabled(),
                message_max_length: default_message_max_length(),
            },
            chat: ChatConfig {
                default_model: default_chat_model(),
                api_endpoint: default_chat_endpoint(),
                timeout_seconds: default_chat_timeout(),
            },
            transcription: TranscriptionConfig {
                model_repo: default_transcription_model_repo(),
                device: default_transcription_device(),
                language: default_transcription_language(),
                beam_size: default_transcription_beam_size(),
                temperature: default_transcription_temperature(),
                quantized: default_transcription_quantized(),
            },
            audio: AudioConfig {
                max_file_size_mb: default_audio_max_file_size(),
                supported_formats: default_audio_supported_formats(),
                output_format: default_audio_output_format(),
                sample_rate: default_audio_sample_rate(),
                channels: default_audio_channels(),
                pitch: default_audio_pitch(),
                amplitude: default_audio_amplitude(),
            },
            storage: StorageConfig {
                temp_dir: default_storage_temp_dir(),
                audio_cache_dir: default_storage_audio_cache_dir(),
                cleanup_interval_minutes: default_storage_cleanup_interval(),
            },
            logging: LoggingConfig {
                level: default_logging_level(),
                format: default_logging_format(),
                chrome_tracing: default_logging_chrome_tracing(),
            },
        }
    }
}

impl Config {
    pub fn load() -> Result<Self, Box<dyn std::error::Error>> {
        let config_path = "config.yaml";

        if !std::path::Path::new(config_path).exists() {
            warn!("Config file {} not found, using defaults", config_path);
            return Ok(Config::default());
        }

        let config_str = fs::read_to_string(config_path)?;
        let config: Config = serde_yaml::from_str(&config_str)?;

        info!("Loaded configuration from {}", config_path);
        Ok(config)
    }

    pub fn server_address(&self) -> String {
        format!("{}:{}", self.server.host, self.server.port)
    }
}