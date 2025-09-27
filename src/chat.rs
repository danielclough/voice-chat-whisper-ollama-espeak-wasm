use crate::errors::AppError;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use tracing::{debug, error};

#[derive(Serialize)]
struct OllamaRequest {
    model: String,
    prompt: String,
    stream: bool,
}

#[derive(Deserialize)]
struct OllamaResponse {
    response: String,
    done: bool,
}

pub struct ChatClient {
    client: Client,
    base_url: String,
}

impl ChatClient {
    pub fn new() -> Self {
        Self {
            client: Client::new(),
            base_url: "http://localhost:11434".to_string(),
        }
    }

    pub fn with_base_url(base_url: String) -> Self {
        Self {
            client: Client::new(),
            base_url,
        }
    }

    pub async fn send_message(&self, message: &str, model: &str) -> Result<String, AppError> {
        let request_body = OllamaRequest {
            model: model.to_string(),
            prompt: message.to_string(),
            stream: false,
        };

        debug!("Sending request to Ollama: {} with model {}", message, model);

        let response = self
            .client
            .post(&format!("{}/api/generate", self.base_url))
            .header("Content-Type", "application/json")
            .json(&request_body)
            .send()
            .await
            .map_err(|e| {
                error!("Failed to send request to Ollama: {}", e);
                AppError::ChatApi(format!("Failed to connect to Ollama: {}", e))
            })?;

        if !response.status().is_success() {
            let status = response.status();
            let error_text = response.text().await.unwrap_or_default();
            error!("Ollama API returned error {}: {}", status, error_text);
            return Err(AppError::ChatApi(format!(
                "Ollama API error {}: {}",
                status, error_text
            )));
        }

        let ollama_response: OllamaResponse = response
            .json()
            .await
            .map_err(|e| {
                error!("Failed to parse Ollama response: {}", e);
                AppError::ChatApi(format!("Invalid response from Ollama: {}", e))
            })?;

        debug!("Received response from Ollama: {}", ollama_response.response);

        if ollama_response.response.trim().is_empty() {
            return Err(AppError::ChatApi("Empty response from Ollama".to_string()));
        }

        Ok(ollama_response.response)
    }

    pub async fn check_model_availability(&self, model: &str) -> Result<bool, AppError> {
        let response = self
            .client
            .get(&format!("{}/api/tags", self.base_url))
            .send()
            .await
            .map_err(|e| AppError::ChatApi(format!("Failed to check models: {}", e)))?;

        if !response.status().is_success() {
            return Ok(false);
        }

        let text = response.text().await.map_err(|e| AppError::ChatApi(format!("Failed to read models response: {}", e)))?;

        Ok(text.contains(model))
    }
}