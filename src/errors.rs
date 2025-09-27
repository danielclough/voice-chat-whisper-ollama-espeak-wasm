use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde_json::json;
use thiserror::Error;

#[derive(Error, Debug)]
pub enum AppError {
    #[error("Bad request: {0}")]
    BadRequest(String),

    #[error("Not found: {0}")]
    NotFound(String),

    #[error("Internal server error: {0}")]
    Internal(String),

    #[error("Chat API error: {0}")]
    ChatApi(String),

    #[error("Audio processing error: {0}")]
    Audio(String),

    #[error("Transcription error: {0}")]
    Transcription(String),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("Multipart error: {0}")]
    Multipart(String),

    #[error("Anyhow error: {0}")]
    Other(#[from] anyhow::Error),
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let (status, error_message) = match self {
            AppError::BadRequest(msg) => (StatusCode::BAD_REQUEST, msg),
            AppError::NotFound(msg) => (StatusCode::NOT_FOUND, msg),
            AppError::Internal(msg) => (StatusCode::INTERNAL_SERVER_ERROR, msg),
            AppError::ChatApi(msg) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Chat service error: {}", msg)),
            AppError::Audio(msg) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Audio processing error: {}", msg)),
            AppError::Transcription(msg) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Transcription error: {}", msg)),
            AppError::Io(err) => (StatusCode::INTERNAL_SERVER_ERROR, format!("IO error: {}", err)),
            AppError::Json(err) => (StatusCode::BAD_REQUEST, format!("JSON parse error: {}", err)),
            AppError::Http(err) => (StatusCode::INTERNAL_SERVER_ERROR, format!("HTTP request error: {}", err)),
            AppError::Multipart(err) => (StatusCode::BAD_REQUEST, format!("Multipart error: {}", err)),
            AppError::Other(err) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Error: {}", err)),
        };

        let body = Json(json!({
            "error": error_message,
        }));

        (status, body).into_response()
    }
}