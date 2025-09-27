use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{
    MediaStream, MediaRecorder, MediaRecorderOptions, Navigator,
    Window, Blob, BlobEvent, MediaDevices, console
};
use js_sys::{Array, Object, Reflect};
use std::rc::Rc;
use std::cell::RefCell;

pub struct AudioHandler {
    media_recorder: Option<MediaRecorder>,
    audio_chunks: Rc<RefCell<Vec<Blob>>>,
    is_recording: bool,
    current_stream: Option<MediaStream>,
    persistent_stream: Option<MediaStream>,
    microphone_enabled: bool,
}

impl AudioHandler {
    pub fn new() -> Result<Self, JsValue> {
        Ok(AudioHandler {
            media_recorder: None,
            audio_chunks: Rc::new(RefCell::new(Vec::new())),
            is_recording: false,
            current_stream: None,
            persistent_stream: None,
            microphone_enabled: false,
        })
    }

    pub async fn enable_microphone(&mut self) -> Result<(), JsValue> {
        if self.microphone_enabled && self.persistent_stream.is_some() {
            return Ok(()); // Already enabled
        }

        console::log_1(&"Requesting microphone access...".into());

        let window = web_sys::window().unwrap();
        let navigator = window.navigator();
        let media_devices = navigator.media_devices()?;

        // Create constraints for audio
        let mut constraints = web_sys::MediaStreamConstraints::new();
        constraints.audio(&JsValue::TRUE);

        // Set audio constraints for better quality
        let audio_constraints = Object::new();
        Reflect::set(&audio_constraints, &"sampleRate".into(), &16000.into())?;
        Reflect::set(&audio_constraints, &"channelCount".into(), &1.into())?;
        Reflect::set(&audio_constraints, &"echoCancellation".into(), &JsValue::TRUE)?;
        Reflect::set(&audio_constraints, &"noiseSuppression".into(), &JsValue::TRUE)?;
        Reflect::set(&audio_constraints, &"autoGainControl".into(), &JsValue::TRUE)?;
        constraints.audio(&audio_constraints);

        let promise = media_devices.get_user_media_with_constraints(&constraints)?;
        let stream = wasm_bindgen_futures::JsFuture::from(promise).await?;
        let stream: MediaStream = stream.dyn_into()?;

        self.persistent_stream = Some(stream);
        self.microphone_enabled = true;

        console::log_1(&"Microphone enabled successfully".into());
        Ok(())
    }

    pub fn disable_microphone(&mut self) {
        if let Some(stream) = &self.persistent_stream {
            let tracks = stream.get_tracks();
            for i in 0..tracks.length() {
                let track = tracks.get(i);
                if let Ok(track) = track.dyn_into::<web_sys::MediaStreamTrack>() {
                    track.stop();
                }
            }
        }

        self.persistent_stream = None;
        self.microphone_enabled = false;
        self.is_recording = false;

        console::log_1(&"Microphone disabled".into());
    }

    pub fn start_recording(&mut self) -> Result<(), JsValue> {
        if self.is_recording {
            return Ok(());
        }

        if !self.microphone_enabled || self.persistent_stream.is_none() {
            return Err(JsValue::from_str("Microphone not enabled"));
        }

        let stream = self.persistent_stream.as_ref().unwrap();

        // Get supported MIME type
        let mime_type = self.get_supported_mime_type();
        let mut options = MediaRecorderOptions::new();
        if !mime_type.is_empty() {
            options.mime_type(&mime_type);
        }

        let media_recorder = MediaRecorder::new_with_media_stream_and_media_recorder_options(stream, &options)?;

        // Set up event handlers
        let chunks = self.audio_chunks.clone();
        let ondataavailable = Closure::wrap(Box::new(move |event: BlobEvent| {
            if let Some(data) = event.data() {
                if data.size() > 0.0 {
                    chunks.borrow_mut().push(data);
                }
            }
        }) as Box<dyn FnMut(BlobEvent)>);

        media_recorder.set_ondataavailable(Some(ondataavailable.as_ref().unchecked_ref()));
        ondataavailable.forget(); // Keep the closure alive

        // Start recording with data collection every 100ms
        media_recorder.start_with_time_slice(100)?;

        self.media_recorder = Some(media_recorder);
        self.is_recording = true;
        self.audio_chunks.borrow_mut().clear();

        console::log_1(&"Recording started".into());
        Ok(())
    }

    pub fn stop_recording(&mut self) -> Result<(), JsValue> {
        if !self.is_recording || self.media_recorder.is_none() {
            return Ok(());
        }

        let media_recorder = self.media_recorder.as_ref().unwrap();
        media_recorder.stop()?;

        self.is_recording = false;
        console::log_1(&"Recording stopped".into());
        Ok(())
    }

    pub fn get_audio_blob(&self) -> Result<Blob, JsValue> {
        let chunks = self.audio_chunks.borrow();
        if chunks.is_empty() {
            return Err(JsValue::from_str("No audio data recorded"));
        }

        let array = Array::new();
        for chunk in chunks.iter() {
            array.push(chunk);
        }

        let mime_type = self.get_supported_mime_type();
        let mut blob_options = web_sys::BlobPropertyBag::new();
        if !mime_type.is_empty() {
            blob_options.type_(&mime_type);
        }

        Blob::new_with_blob_sequence_and_options(&array, &blob_options)
    }

    pub fn get_supported_mime_type(&self) -> String {
        // Check browser support for different audio formats
        let mime_types = [
            "audio/webm;codecs=opus",
            "audio/webm",
            "audio/mp4",
            "",
        ];

        for mime_type in &mime_types {
            if mime_type.is_empty() || MediaRecorder::is_type_supported(mime_type) {
                return mime_type.to_string();
            }
        }

        String::new()
    }

    pub fn is_microphone_enabled(&self) -> bool {
        self.microphone_enabled
    }

    pub fn is_recording(&self) -> bool {
        self.is_recording
    }

    pub fn is_secure_context() -> bool {
        let window = web_sys::window().unwrap();
        let location = window.location();
        let protocol = location.protocol().unwrap_or_default();
        let hostname = location.hostname().unwrap_or_default();

        protocol == "https:" || hostname == "localhost" || hostname == "127.0.0.1"
    }

    pub fn check_media_devices_support() -> bool {
        let window = web_sys::window().unwrap();
        let navigator = window.navigator();

        // Check if MediaDevices API is available
        if navigator.media_devices().is_err() {
            return false;
        }

        // Check if MediaRecorder is available
        let global = js_sys::global();
        let media_recorder_constructor = Reflect::get(&global, &"MediaRecorder".into());
        media_recorder_constructor.is_ok() && !media_recorder_constructor.unwrap().is_undefined()
    }
}