use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{
    Document, Element, HtmlElement, HtmlTextAreaElement, HtmlButtonElement,
    HtmlSelectElement, HtmlInputElement, Window, Event, console, DomTokenList
};
use crate::audio::AudioHandler;
use crate::api::ApiClient;
use crate::dom::DomHelper;
use std::rc::Rc;
use std::cell::RefCell;

pub struct VoiceChatter {
    // DOM elements
    messages: Element,
    message_input: HtmlTextAreaElement,
    send_btn: HtmlButtonElement,
    record_btn: HtmlButtonElement,
    model_select: HtmlSelectElement,
    status_indicator: Element,
    mic_toggle: HtmlInputElement,
    mic_toggle_element: Element,

    // Handlers
    audio_handler: Rc<RefCell<AudioHandler>>,
    api_client: ApiClient,
    dom_helper: DomHelper,

    // State
    is_processing: bool,
}

impl VoiceChatter {
    pub fn new() -> Result<Self, JsValue> {
        let window = web_sys::window().unwrap();
        let document = window.document().unwrap();

        let messages = document.get_element_by_id("messages")
            .ok_or_else(|| JsValue::from_str("Could not find messages element"))?;

        let message_input = document.get_element_by_id("messageInput")
            .ok_or_else(|| JsValue::from_str("Could not find messageInput element"))?
            .dyn_into::<HtmlTextAreaElement>()?;

        let send_btn = document.get_element_by_id("sendBtn")
            .ok_or_else(|| JsValue::from_str("Could not find sendBtn element"))?
            .dyn_into::<HtmlButtonElement>()?;

        let record_btn = document.get_element_by_id("recordBtn")
            .ok_or_else(|| JsValue::from_str("Could not find recordBtn element"))?
            .dyn_into::<HtmlButtonElement>()?;

        let model_select = document.get_element_by_id("modelSelect")
            .ok_or_else(|| JsValue::from_str("Could not find modelSelect element"))?
            .dyn_into::<HtmlSelectElement>()?;

        let status_indicator = document.get_element_by_id("statusIndicator")
            .ok_or_else(|| JsValue::from_str("Could not find statusIndicator element"))?;

        let mic_toggle = document.get_element_by_id("micToggle")
            .ok_or_else(|| JsValue::from_str("Could not find micToggle element"))?
            .dyn_into::<HtmlInputElement>()?;

        let mic_toggle_element = document.query_selector(".mic-toggle")?
            .ok_or_else(|| JsValue::from_str("Could not find mic-toggle element"))?;

        Ok(VoiceChatter {
            messages,
            message_input,
            send_btn,
            record_btn,
            model_select,
            status_indicator,
            mic_toggle,
            mic_toggle_element,
            audio_handler: Rc::new(RefCell::new(AudioHandler::new()?)),
            api_client: ApiClient::new(),
            dom_helper: DomHelper::new(),
            is_processing: false,
        })
    }

    pub fn init(&mut self) -> Result<(), JsValue> {
        console::log_1(&"Initializing VoiceChatter...".into());

        self.init_event_listeners()?;
        self.check_media_devices_support()?;
        self.auto_resize_textarea();
        self.load_saved_model_preference();
        self.update_record_button_state();

        console::log_1(&"VoiceChatter initialization complete".into());
        Ok(())
    }

    fn init_event_listeners(&self) -> Result<(), JsValue> {
        // Send button click event
        {
            let audio_handler = self.audio_handler.clone();
            let api_client = ApiClient::new();
            let dom_helper = DomHelper::new();
            let message_input = self.message_input.clone();
            let model_select = self.model_select.clone();

            let closure = Closure::wrap(Box::new(move |_event: Event| {
                let message = message_input.value().trim().to_string();
                if message.is_empty() {
                    return;
                }

                let model = model_select.value();

                // Clear input and show user message
                message_input.set_value("");
                dom_helper.auto_resize_textarea("messageInput");
                dom_helper.clear_empty_state();
                dom_helper.add_message("user", &message, None, false);
                dom_helper.set_loading_state(true);

                // Clone references for the async block
                let api_client_async = api_client.clone();
                let dom_helper_async = dom_helper.clone();
                let message_for_api = message.clone();
                let model_for_api = model.clone();

                // Send message asynchronously
                wasm_bindgen_futures::spawn_local(async move {
                    match api_client_async.send_chat_message(&message_for_api, &model_for_api).await {
                        Ok(response) => {
                            dom_helper_async.add_message("assistant", &response.response, Some(&response.audio_url), false);
                            dom_helper_async.show_status("✓ Message sent");
                        }
                        Err(error) => {
                            let error_msg = format!("Sorry, there was an error: {}", error.as_string().unwrap_or_default());
                            dom_helper_async.add_message("assistant", &error_msg, None, true);
                            dom_helper_async.show_error(&format!("Failed to send message: {}", error.as_string().unwrap_or_default()));
                        }
                    }
                    dom_helper_async.set_loading_state(false);
                });
            }) as Box<dyn FnMut(Event)>);

            self.send_btn.set_onclick(Some(closure.as_ref().unchecked_ref()));
            closure.forget();
        }

        // Enter key to send message
        {
            let send_btn = self.send_btn.clone();
            let closure = Closure::wrap(Box::new(move |event: Event| {
                let keyboard_event = event.clone().dyn_into::<web_sys::KeyboardEvent>().unwrap();
                if keyboard_event.key() == "Enter" && !keyboard_event.shift_key() {
                    event.prevent_default();
                    send_btn.click();
                }
            }) as Box<dyn FnMut(Event)>);

            self.message_input.set_onkeypress(Some(closure.as_ref().unchecked_ref()));
            closure.forget();
        }

        // Auto-resize textarea on input
        {
            let dom_helper = DomHelper::new();
            let closure = Closure::wrap(Box::new(move |_event: Event| {
                dom_helper.auto_resize_textarea("messageInput");
            }) as Box<dyn FnMut(Event)>);

            self.message_input.set_oninput(Some(closure.as_ref().unchecked_ref()));
            closure.forget();
        }

        // Model selection change
        {
            let dom_helper = DomHelper::new();
            let closure = Closure::wrap(Box::new(move |event: Event| {
                let target = event.target().unwrap();
                let select: HtmlSelectElement = target.dyn_into().unwrap();
                let model = select.value();

                // Save to localStorage
                let _ = dom_helper.set_local_storage_item("selectedModel", &model);
                dom_helper.show_status(&format!("Switched to {}", model));
            }) as Box<dyn FnMut(Event)>);

            self.model_select.set_onchange(Some(closure.as_ref().unchecked_ref()));
            closure.forget();
        }

        // Microphone toggle change event
        {
            let audio_handler = self.audio_handler.clone();
            let dom_helper = DomHelper::new();
            let mic_toggle_element = self.mic_toggle_element.clone();
            let record_btn = self.record_btn.clone();

            let closure = Closure::wrap(Box::new(move |event: Event| {
                let target = event.target().unwrap();
                let checkbox: HtmlInputElement = target.dyn_into().unwrap();
                let enabled = checkbox.checked();

                console::log_1(&format!("Microphone toggle changed: {}", enabled).into());

                // Clone references for the async block
                let audio_handler_async = audio_handler.clone();
                let dom_helper_async = dom_helper.clone();
                let mic_toggle_element_async = mic_toggle_element.clone();
                let record_btn_async = record_btn.clone();
                let checkbox_async = checkbox.clone();

                // Handle async microphone operation
                wasm_bindgen_futures::spawn_local(async move {
                    if enabled {
                        dom_helper_async.show_status("🔍 Requesting microphone access...");
                        if let Ok(html_element) = mic_toggle_element_async.clone().dyn_into::<HtmlElement>() {
                            let mic_toggle_class_list = html_element.class_list();
                            let _ = mic_toggle_class_list.remove_1("error");
                        }

                        let enable_result = {
                            audio_handler_async.borrow_mut().enable_microphone()
                        }.await;

                        match enable_result {
                            Ok(()) => {
                                dom_helper_async.show_status("✓ Microphone enabled");
                                console::log_1(&"Microphone enabled successfully".into());

                                // Update record button state
                                record_btn_async.set_disabled(false);
                                let _ = record_btn_async.set_attribute("title", "Hold to record");
                                let record_btn_element: &HtmlElement = record_btn_async.as_ref();
                                record_btn_element.style().set_property("opacity", "1").unwrap_or(());
                            }
                            Err(error) => {
                                console::error_1(&format!("Failed to enable microphone: {:?}", error).into());
                                if let Ok(html_element) = mic_toggle_element_async.clone().dyn_into::<HtmlElement>() {
                                    let mic_toggle_class_list = html_element.class_list();
                                    let _ = mic_toggle_class_list.add_1("error");
                                }

                                // Uncheck the toggle since mic access failed
                                checkbox_async.set_checked(false);

                                // Show appropriate error message
                                let error_msg = if error.as_string().unwrap_or_default().contains("NotAllowedError") {
                                    "Microphone access denied. Please allow microphone access."
                                } else if error.as_string().unwrap_or_default().contains("NotFoundError") {
                                    "No microphone found. Please connect a microphone."
                                } else if error.as_string().unwrap_or_default().contains("NotReadableError") {
                                    "Microphone is being used by another application."
                                } else {
                                    "Failed to enable microphone. Please try again."
                                };

                                dom_helper_async.show_error(error_msg);

                                // Keep record button disabled
                                record_btn_async.set_disabled(true);
                                let _ = record_btn_async.set_attribute("title", "Enable microphone to record");
                                let record_btn_element: &HtmlElement = record_btn_async.as_ref();
                                record_btn_element.style().set_property("opacity", "0.5").unwrap_or(());
                            }
                        }
                    } else {
                        // Disable microphone
                        {
                            audio_handler_async.borrow_mut().disable_microphone();
                        }
                        dom_helper_async.show_status("Microphone disabled");

                        // Don't explicitly set checkbox state here - user already toggled it off
                        // Only set checkbox state in error conditions to revert invalid changes

                        if let Ok(html_element) = mic_toggle_element_async.clone().dyn_into::<HtmlElement>() {
                            let mic_toggle_class_list = html_element.class_list();
                            let _ = mic_toggle_class_list.remove_1("error");
                        }

                        // Update record button state
                        record_btn_async.set_disabled(true);
                        let _ = record_btn_async.set_attribute("title", "Enable microphone to record");
                        let record_btn_element: &HtmlElement = record_btn_async.as_ref();
                        record_btn_element.style().set_property("opacity", "0.5").unwrap_or(());

                        console::log_1(&"Microphone disabled".into());
                    }
                });
            }) as Box<dyn FnMut(Event)>);

            self.mic_toggle.set_onchange(Some(closure.as_ref().unchecked_ref()));
            closure.forget();
        }

        // Record button mousedown event (start recording)
        {
            let audio_handler = self.audio_handler.clone();
            let dom_helper = DomHelper::new();
            let record_btn = self.record_btn.clone();

            let closure = Closure::wrap(Box::new(move |_event: Event| {
                let audio_handler_clone = audio_handler.clone();
                let dom_helper_clone = dom_helper.clone();
                let record_btn_clone = record_btn.clone();

                if !audio_handler.borrow().is_microphone_enabled() {
                    dom_helper.show_error("Please enable microphone first");
                    return;
                }

                match audio_handler.borrow_mut().start_recording() {
                    Ok(()) => {
                        console::log_1(&"Recording started via button".into());
                        dom_helper.show_status("🔴 Recording...");

                        // Add recording class for visual feedback
                        if let Ok(html_element) = record_btn.clone().dyn_into::<HtmlElement>() {
                            let class_list = html_element.class_list();
                            let _ = class_list.add_1("recording");
                        }
                    }
                    Err(error) => {
                        console::error_1(&format!("Failed to start recording: {:?}", error).into());
                        dom_helper.show_error("Failed to start recording");
                    }
                }
            }) as Box<dyn FnMut(Event)>);

            self.record_btn.set_onmousedown(Some(closure.as_ref().unchecked_ref()));
            closure.forget();
        }

        // Record button mouseup event (stop recording)
        {
            let audio_handler = self.audio_handler.clone();
            let dom_helper = DomHelper::new();
            let record_btn = self.record_btn.clone();
            let api_client = ApiClient::new();
            let message_input = self.message_input.clone();
            let send_btn = self.send_btn.clone();

            let closure = Closure::wrap(Box::new(move |_event: Event| {
                // Check if recording first (separate scope)
                let is_recording = {
                    audio_handler.borrow().is_recording()
                };

                if !is_recording {
                    return;
                }

                // Stop recording and get audio blob in a single operation
                let audio_blob_result = {
                    let mut handler = audio_handler.borrow_mut();
                    match handler.stop_recording() {
                        Ok(()) => handler.get_audio_blob(),
                        Err(e) => Err(e),
                    }
                };

                match audio_blob_result {
                    Ok(audio_blob) => {
                        console::log_1(&"Recording stopped via button".into());
                        dom_helper.show_status("⏹️ Recording stopped");

                        // Remove recording class
                        if let Ok(html_element) = record_btn.clone().dyn_into::<HtmlElement>() {
                            let class_list = html_element.class_list();
                            let _ = class_list.remove_1("recording");
                        }

                        // Process the audio blob
                        console::log_1(&format!("Audio blob created, size: {}", audio_blob.size()).into());
                        dom_helper.show_status("🔄 Processing audio...");

                        // Clone references for the async block
                        let api_client_async = api_client.clone();
                        let dom_helper_async = dom_helper.clone();
                        let message_input_async = message_input.clone();
                        let send_btn_async = send_btn.clone();

                        // Process transcription asynchronously
                        wasm_bindgen_futures::spawn_local(async move {
                            match api_client_async.transcribe_audio(audio_blob).await {
                                Ok(transcription_response) => {
                                    console::log_1(&format!("Transcription successful: {}", transcription_response.text).into());

                                    let transcribed_text = transcription_response.text.trim();
                                    if !transcribed_text.is_empty() {
                                        // Put transcribed text in message input
                                        message_input_async.set_value(transcribed_text);
                                        dom_helper_async.auto_resize_textarea("messageInput");
                                        dom_helper_async.show_status("✓ Transcription complete");

                                        // Auto-send after a short delay (like JavaScript version)
                                        let send_btn_for_timeout = send_btn_async.clone();
                                        let message_input_for_timeout = message_input_async.clone();
                                        let timeout_closure = Closure::wrap(Box::new(move || {
                                            if !message_input_for_timeout.value().trim().is_empty() {
                                                send_btn_for_timeout.click();
                                            }
                                        }) as Box<dyn FnMut()>);

                                        let window = web_sys::window().unwrap();
                                        let _ = window.set_timeout_with_callback_and_timeout_and_arguments_0(
                                            timeout_closure.as_ref().unchecked_ref(),
                                            500,
                                        );
                                        timeout_closure.forget();
                                    } else {
                                        dom_helper_async.show_error("No speech detected in recording");
                                    }
                                }
                                Err(error) => {
                                    console::error_1(&format!("Transcription failed: {:?}", error).into());
                                    dom_helper_async.show_error("Transcription failed");
                                }
                            }
                        });
                    }
                    Err(error) => {
                        console::error_1(&format!("Failed to stop recording: {:?}", error).into());
                        dom_helper.show_error("Failed to stop recording");
                    }
                }
            }) as Box<dyn FnMut(Event)>);

            self.record_btn.set_onmouseup(Some(closure.as_ref().unchecked_ref()));
            closure.forget();
        }

        // Record button mouseleave event (stop recording if user drags away)
        {
            let audio_handler = self.audio_handler.clone();
            let dom_helper = DomHelper::new();
            let record_btn = self.record_btn.clone();

            let closure = Closure::wrap(Box::new(move |_event: Event| {
                // Check if recording first (separate scope)
                let is_recording = {
                    audio_handler.borrow().is_recording()
                };

                if !is_recording {
                    return;
                }

                // Stop recording in separate borrow
                match audio_handler.borrow_mut().stop_recording() {
                    Ok(()) => {
                        console::log_1(&"Recording stopped via mouse leave".into());
                        dom_helper.show_status("Recording cancelled");

                        // Remove recording class
                        if let Ok(html_element) = record_btn.clone().dyn_into::<HtmlElement>() {
                            let class_list = html_element.class_list();
                            let _ = class_list.remove_1("recording");
                        }
                    }
                    Err(error) => {
                        console::error_1(&format!("Failed to stop recording on mouse leave: {:?}", error).into());
                    }
                }
            }) as Box<dyn FnMut(Event)>);

            self.record_btn.set_onmouseleave(Some(closure.as_ref().unchecked_ref()));
            closure.forget();
        }

        console::log_1(&"Event listeners initialized".into());
        Ok(())
    }

    fn check_media_devices_support(&self) -> Result<(), JsValue> {
        if !AudioHandler::check_media_devices_support() {
            console::error_1(&"Media devices not supported".into());
            let record_btn: &HtmlElement = self.record_btn.as_ref();
            record_btn.style().set_property("display", "none")?;
            self.dom_helper.show_error("Voice recording is not supported in this browser. Please use a modern browser like Chrome, Firefox, or Safari.");
            return Ok(());
        }

        if !AudioHandler::is_secure_context() {
            console::error_1(&"Microphone access requires HTTPS".into());
            let record_btn: &HtmlElement = self.record_btn.as_ref();
            record_btn.style().set_property("display", "none")?;
            self.dom_helper.show_error("Microphone access requires a secure connection (HTTPS). Voice recording is not available.");
            return Ok(());
        }

        console::log_1(&"Media devices support check passed".into());
        Ok(())
    }

    fn auto_resize_textarea(&self) {
        self.dom_helper.auto_resize_textarea("messageInput");
    }

    fn load_saved_model_preference(&self) {
        if let Some(saved_model) = self.dom_helper.get_local_storage_item("selectedModel") {
            self.model_select.set_value(&saved_model);
        }
    }

    fn update_record_button_state(&self) {
        let audio_handler = self.audio_handler.borrow();
        if audio_handler.is_microphone_enabled() {
            self.record_btn.set_disabled(false);
            let _ = self.record_btn.set_attribute("title", "Hold to record");
            let record_btn: &HtmlElement = self.record_btn.as_ref();
            record_btn.style().set_property("opacity", "1").unwrap_or(());
        } else {
            self.record_btn.set_disabled(true);
            let _ = self.record_btn.set_attribute("title", "Enable microphone to record");
            let record_btn: &HtmlElement = self.record_btn.as_ref();
            record_btn.style().set_property("opacity", "0.5").unwrap_or(());
        }
    }
}