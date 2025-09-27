mod audio;
mod chat;
mod config;
mod errors;
mod transcription;

use axum::{
    extract::{Path, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use axum::extract::Multipart;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tower_http::{cors::CorsLayer, services::ServeDir};
use tracing::{info, warn};
use uuid::Uuid;

use crate::errors::AppError;
use crate::config::Config;

#[derive(Clone)]
struct AppState {
    audio_handler: Arc<audio::AudioHandler>,
    chat_client: Arc<chat::ChatClient>,
    transcriber: Arc<transcription::Transcriber>,
    config: Arc<Config>,
}

#[derive(Deserialize)]
struct ChatRequest {
    message: String,
    model: Option<String>,
}

#[derive(Serialize)]
struct ChatResponse {
    response: String,
    audio_url: String,
}

#[derive(Serialize)]
struct TranscriptionResponse {
    text: String,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt::init();

    let config = Arc::new(Config::load()?);

    let app_state = AppState {
        audio_handler: Arc::new(audio::AudioHandler::new(&config.audio).await?),
        chat_client: Arc::new(chat::ChatClient::with_base_url(config.chat.api_endpoint.clone())),
        transcriber: Arc::new(transcription::Transcriber::new_with_config(&config.transcription).await?),
        config: config.clone(),
    };

    let app = Router::new()
        .route("/api/chat", post(handle_chat))
        .route("/api/transcribe", post(handle_transcribe))
        .route("/api/audio/:filename", get(serve_audio))
        .nest_service("/", ServeDir::new("static"))
        .layer(CorsLayer::permissive())
        .with_state(app_state);

    let addr = config.server_address();
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    info!("Server running on http://{}", addr);

    axum::serve(listener, app).await?;
    Ok(())
}

async fn handle_chat(
    State(state): State<AppState>,
    Json(request): Json<ChatRequest>,
) -> Result<Json<ChatResponse>, AppError> {
    if request.message.trim().is_empty() {
        return Err(AppError::BadRequest("Message cannot be empty".to_string()));
    }

    if request.message.len() > state.config.server.message_max_length {
        return Err(AppError::BadRequest("Message too long".to_string()));
    }

    let model = request.model.unwrap_or_else(|| state.config.chat.default_model.clone());
    let ollama_response = state
        .chat_client
        .send_message(&request.message, &model)
        .await?;

    let audio_filename = state
        .audio_handler
        .generate_speech(&ollama_response)
        .await?;

    Ok(Json(ChatResponse {
        response: ollama_response,
        audio_url: format!("/api/audio/{}", audio_filename),
    }))
}

async fn handle_transcribe(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Result<Json<TranscriptionResponse>, AppError> {
    info!("Starting transcription request");

    while let Some(field) = multipart.next_field().await.map_err(|e| AppError::Multipart(e.to_string()))? {
        let field_name = field.name().unwrap_or("unknown");
        let content_type = field.content_type().map(|ct| ct.to_string()).unwrap_or_else(|| "unknown".to_string());

        info!("Processing multipart field: name='{}', content_type='{}'", field_name, content_type);

        if field_name == "audio" {
            let data = field.bytes().await.map_err(|e| AppError::Multipart(e.to_string()))?;

            info!("Audio field received: {} bytes", data.len());

            if data.is_empty() {
                return Err(AppError::BadRequest("Audio field is empty".to_string()));
            }

            if data.len() > (state.config.audio.max_file_size_mb * 1024 * 1024) as usize {
                return Err(AppError::BadRequest("Audio file too large".to_string()));
            }

            // Log first 16 bytes for format detection
            let preview_bytes = std::cmp::min(16, data.len());
            let hex_preview = data[..preview_bytes]
                .iter()
                .map(|b| format!("{:02X}", b))
                .collect::<Vec<_>>()
                .join(" ");
            info!("Audio data header (first {} bytes): {}", preview_bytes, hex_preview);

            // Check for WebM magic bytes
            if data.len() >= 4 {
                if data[0..4] == [0x1A, 0x45, 0xDF, 0xA3] {
                    info!("Detected WebM format (EBML header found)");
                } else if data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == b"WAVE" {
                    info!("Detected WAV format");
                } else {
                    warn!("Unknown audio format - first 4 bytes: {:02X} {:02X} {:02X} {:02X}",
                          data[0], data[1], data[2], data[3]);
                }
            }

            let temp_file = tempfile::NamedTempFile::new()?;
            info!("Created temporary file: {}", temp_file.path().display());

            tokio::fs::write(temp_file.path(), &data).await?;
            info!("Wrote {} bytes to temporary file", data.len());

            // Verify the temp file was written correctly
            let temp_file_size = std::fs::metadata(temp_file.path())
                .map(|m| m.len())
                .unwrap_or(0);
            info!("Temporary file size after write: {} bytes", temp_file_size);

            if temp_file_size != data.len() as u64 {
                warn!("File size mismatch! Expected {}, got {}", data.len(), temp_file_size);
            }

            // Save a debug copy of the original WebM file
            let debug_webm_path = format!("{}/debug/original_{}.webm",
                state.config.storage.audio_cache_dir,
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_secs());

            if let Err(e) = tokio::fs::write(&debug_webm_path, &data).await {
                warn!("Failed to save debug WebM file: {}", e);
            } else {
                info!("Saved debug copy of original WebM file to: {}", debug_webm_path);
            }

            let transcription = state
                .transcriber
                .transcribe_file(temp_file.path())
                .await?;

            return Ok(Json(TranscriptionResponse {
                text: transcription,
            }));
        } else {
            info!("Skipping non-audio field: {}", field_name);
        }
    }

    Err(AppError::BadRequest("No audio field found".to_string()))
}

async fn serve_audio(
    Path(filename): Path<String>,
) -> Result<Response, AppError> {
    if !is_valid_filename(&filename) {
        return Err(AppError::BadRequest("Invalid filename".to_string()));
    }

    let file_path = format!("{}/{}", "static/audio", filename);

    match tokio::fs::read(&file_path).await {
        Ok(data) => {
            let response = Response::builder()
                .header(header::CONTENT_TYPE, "audio/wav")
                .header(header::CACHE_CONTROL, "public, max-age=3600")
                .body(data.into())
                .map_err(|e| AppError::Internal(format!("Failed to build response: {}", e)))?;
            Ok(response)
        }
        Err(_) => {
            warn!("Audio file not found: {}", file_path);
            Err(AppError::NotFound("Audio file not found".to_string()))
        }
    }
}

fn is_valid_filename(filename: &str) -> bool {
    if filename.is_empty() || filename.len() > 100 {
        return false;
    }

    if filename.contains("..") || filename.contains('/') || filename.contains('\\') {
        return false;
    }

    filename.chars().all(|c| {
        c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.'
    })
}
