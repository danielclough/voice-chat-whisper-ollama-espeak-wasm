use wasm_bindgen::prelude::*;
use serde::{Deserialize, Serialize};
use gloo_net::http::Request;
use web_sys::{Blob, FormData, console};

#[derive(Serialize)]
pub struct ChatRequest {
    pub message: String,
    pub model: String,
}

#[derive(Deserialize)]
pub struct ChatResponse {
    pub response: String,
    pub audio_url: String,
}

#[derive(Deserialize)]
pub struct TranscriptionResponse {
    pub text: String,
}

#[derive(Deserialize)]
pub struct ErrorResponse {
    pub error: String,
}

#[derive(Clone)]
pub struct ApiClient {}

impl ApiClient {
    pub fn new() -> Self {
        ApiClient {}
    }

    pub async fn send_chat_message(&self, message: &str, model: &str) -> Result<ChatResponse, JsValue> {
        let request = ChatRequest {
            message: message.to_string(),
            model: model.to_string(),
        };

        console::log_1(&format!("Sending chat message: {}", message).into());

        let response = Request::post("/api/chat")
            .header("Content-Type", "application/json")
            .json(&request)
            .map_err(|e| JsValue::from_str(&format!("Failed to serialize request: {:?}", e)))?
            .send()
            .await
            .map_err(|e| JsValue::from_str(&format!("Request failed: {:?}", e)))?;

        if !response.ok() {
            let status = response.status();
            let status_text = response.status_text();

            // Try to get error details from response body
            let error_text = match response.text().await {
                Ok(text) => {
                    match serde_json::from_str::<ErrorResponse>(&text) {
                        Ok(error_resp) => error_resp.error,
                        Err(_) => text,
                    }
                }
                Err(_) => format!("HTTP {} {}", status, status_text),
            };

            return Err(JsValue::from_str(&error_text));
        }

        let chat_response: ChatResponse = response.json().await
            .map_err(|e| JsValue::from_str(&format!("Failed to parse response: {:?}", e)))?;

        console::log_1(&"Chat message sent successfully".into());
        Ok(chat_response)
    }

    pub async fn transcribe_audio(&self, audio_blob: Blob) -> Result<TranscriptionResponse, JsValue> {
        console::log_1(&format!("Transcribing audio blob of size: {}", audio_blob.size()).into());

        // Create FormData and append the blob
        let form_data = FormData::new().map_err(|e| JsValue::from_str(&format!("Failed to create FormData: {:?}", e)))?;

        form_data.append_with_blob("audio", &audio_blob)
            .map_err(|e| JsValue::from_str(&format!("Failed to append audio blob: {:?}", e)))?;

        let response = Request::post("/api/transcribe")
            .body(form_data)
            .map_err(|e| JsValue::from_str(&format!("Failed to set request body: {:?}", e)))?
            .send()
            .await
            .map_err(|e| JsValue::from_str(&format!("Transcription request failed: {:?}", e)))?;

        if !response.ok() {
            let status = response.status();
            let status_text = response.status_text();

            // Try to get error details from response body
            let error_text = match response.text().await {
                Ok(text) => {
                    match serde_json::from_str::<ErrorResponse>(&text) {
                        Ok(error_resp) => error_resp.error,
                        Err(_) => text,
                    }
                }
                Err(_) => format!("HTTP {} {}", status, status_text),
            };

            return Err(JsValue::from_str(&error_text));
        }

        let transcription_response: TranscriptionResponse = response.json().await
            .map_err(|e| JsValue::from_str(&format!("Failed to parse transcription response: {:?}", e)))?;

        console::log_1(&format!("Transcription successful: {}", transcription_response.text).into());
        Ok(transcription_response)
    }
}