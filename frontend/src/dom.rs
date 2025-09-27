use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{Document, Element, HtmlElement, HtmlAudioElement, Window, console, Storage};

#[derive(Clone)]
pub struct DomHelper {
    window: Window,
    document: Document,
}

impl DomHelper {
    pub fn new() -> Self {
        let window = web_sys::window().unwrap();
        let document = window.document().unwrap();

        DomHelper {
            window,
            document,
        }
    }

    pub fn show_status(&self, message: &str) {
        if let Some(status_indicator) = self.document.get_element_by_id("statusIndicator") {
            status_indicator.set_text_content(Some(message));

            if let Ok(html_element) = status_indicator.dyn_into::<HtmlElement>() {
                let class_list = html_element.class_list();
                let _ = class_list.add_1("show");

                // Remove the 'show' class after 3 seconds
                let element_clone = html_element.clone();
                let closure = Closure::wrap(Box::new(move || {
                    let class_list = element_clone.class_list();
                    let _ = class_list.remove_1("show");
                }) as Box<dyn FnMut()>);

                let _ = self.window.set_timeout_with_callback_and_timeout_and_arguments_0(
                    closure.as_ref().unchecked_ref(),
                    3000,
                );
                closure.forget();
            }
        }
    }

    pub fn show_error(&self, message: &str) {
        console::error_1(&format!("App Error: {}", message).into());
        self.show_status(&format!("❌ {}", message));

        // Log detailed error in development
        if self.is_development() {
            console::error_1(&format!("Detailed error: {}", message).into());
        }
    }

    pub fn add_message(&self, role: &str, content: &str, audio_url: Option<&str>, is_error: bool) {
        if let Some(messages) = self.document.get_element_by_id("messages") {
            // Clear empty state first
            self.clear_empty_state();

            let message_div = self.document.create_element("div").unwrap();
            let class_name = format!("{}-message", role);
            let _ = message_div.set_attribute("class", &format!("message {}", class_name));

            if is_error {
                if let Ok(html_element) = message_div.clone().dyn_into::<HtmlElement>() {
                    let class_list = html_element.class_list();
                    let _ = class_list.add_1("error-message");
                }
            }

            // Create content div
            let content_div = self.document.create_element("div").unwrap();
            let _ = content_div.set_attribute("class", "message-content");
            content_div.set_text_content(Some(content));
            let _ = message_div.append_child(&content_div);

            // Add audio player if audio URL is provided and not an error
            if let Some(audio_url) = audio_url {
                if !is_error {
                    let audio_player = self.document.create_element("div").unwrap();
                    let _ = audio_player.set_attribute("class", "audio-player");
                    audio_player.set_inner_html(&format!(
                        r#"<audio controls preload="metadata">
                            <source src="{}" type="audio/wav">
                            Your browser does not support the audio element.
                        </audio>"#,
                        audio_url
                    ));
                    let _ = message_div.append_child(&audio_player);

                    // Auto-play the audio response
                    if let Some(audio) = audio_player.query_selector("audio").unwrap() {
                        let audio: HtmlAudioElement = audio.dyn_into().unwrap();
                        let play_closure = Closure::wrap(Box::new(move || {
                            let play_promise = audio.play();
                            if let Ok(promise) = play_promise {
                                let _promise = promise; // Handle promise to prevent JS errors
                            }
                        }) as Box<dyn FnMut()>);

                        let _ = self.window.set_timeout_with_callback_and_timeout_and_arguments_0(
                            play_closure.as_ref().unchecked_ref(),
                            100,
                        );
                        play_closure.forget();
                    }
                }
            }

            let _ = messages.append_child(&message_div);
            self.scroll_to_bottom();
        }
    }

    pub fn clear_empty_state(&self) {
        if let Some(messages) = self.document.get_element_by_id("messages") {
            if let Some(empty_state) = messages.query_selector(".empty-state").unwrap() {
                let _ = empty_state.remove();
            }
        }
    }

    pub fn scroll_to_bottom(&self) {
        if let Some(messages) = self.document.get_element_by_id("messages") {
            let closure = Closure::wrap(Box::new(move || {
                messages.set_scroll_top(messages.scroll_height());
            }) as Box<dyn FnMut()>);

            let _ = self.window.set_timeout_with_callback_and_timeout_and_arguments_0(
                closure.as_ref().unchecked_ref(),
                100,
            );
            closure.forget();
        }
    }

    pub fn set_loading_state(&self, loading: bool) {
        // Update send button
        if let Some(send_btn) = self.document.get_element_by_id("sendBtn") {
            let send_btn: HtmlElement = send_btn.dyn_into().unwrap();
            send_btn.set_attribute("disabled", if loading { "true" } else { "" }).unwrap_or(());
        }

        // Update record button
        if let Some(record_btn) = self.document.get_element_by_id("recordBtn") {
            let record_btn: HtmlElement = record_btn.dyn_into().unwrap();
            record_btn.set_attribute("disabled", if loading { "true" } else { "" }).unwrap_or(());
        }

        // Update message input
        if let Some(message_input) = self.document.get_element_by_id("messageInput") {
            let message_input: HtmlElement = message_input.dyn_into().unwrap();
            message_input.set_attribute("disabled", if loading { "true" } else { "" }).unwrap_or(());
        }

        // Show/hide loading indicator in send button
        if let Some(send_btn) = self.document.get_element_by_id("sendBtn") {
            if let Some(btn_text) = send_btn.query_selector(".btn-text").unwrap() {
                let btn_text: HtmlElement = btn_text.dyn_into().unwrap();
                btn_text.style().set_property("display", if loading { "none" } else { "block" }).unwrap_or(());
            }

            if let Some(loading_div) = send_btn.query_selector(".loading").unwrap() {
                let loading_div: HtmlElement = loading_div.dyn_into().unwrap();
                loading_div.style().set_property("display", if loading { "flex" } else { "none" }).unwrap_or(());
            }
        }
    }

    pub fn get_local_storage_item(&self, key: &str) -> Option<String> {
        if let Ok(Some(storage)) = self.window.local_storage() {
            storage.get_item(key).unwrap_or(None)
        } else {
            None
        }
    }

    pub fn set_local_storage_item(&self, key: &str, value: &str) -> Result<(), JsValue> {
        if let Ok(Some(storage)) = self.window.local_storage() {
            storage.set_item(key, value)?;
        }
        Ok(())
    }

    pub fn auto_resize_textarea(&self, textarea_id: &str) {
        if let Some(textarea) = self.document.get_element_by_id(textarea_id) {
            let textarea: HtmlElement = textarea.dyn_into().unwrap();

            // Reset height to auto to get the correct scroll height
            textarea.style().set_property("height", "auto").unwrap_or(());

            let scroll_height = textarea.scroll_height();
            let new_height = std::cmp::min(scroll_height, 120);

            textarea.style().set_property("height", &format!("{}px", new_height)).unwrap_or(());
        }
    }

    fn is_development(&self) -> bool {
        let hostname = self.window.location().hostname().unwrap_or_default();
        hostname == "localhost" || hostname == "127.0.0.1"
    }
}