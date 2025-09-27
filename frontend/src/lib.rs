use wasm_bindgen::prelude::*;

// When the `wee_alloc` feature is enabled, use `wee_alloc` as the global
// allocator.
#[cfg(feature = "wee_alloc")]
#[global_allocator]
static ALLOC: wee_alloc::WeeAlloc = wee_alloc::WeeAlloc::INIT;

// Import the `console.log` function from the browser
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console)]
    fn log(s: &str);
}

// Define a macro to make console.log easier to use
macro_rules! console_log {
    ($($t:tt)*) => (log(&format_args!($($t)*).to_string()))
}

mod voice_chat;
mod audio;
mod api;
mod dom;
mod utils;

use voice_chat::VoiceChatter;

// This is like the JS `new VoiceChatter()` constructor
#[wasm_bindgen]
pub fn init_voice_chat() -> Result<(), JsValue> {
    // Set panic hook for better error messages in development
    console_error_panic_hook::set_once();

    console_log!("Initializing WASM VoiceChatter...");

    match VoiceChatter::new() {
        Ok(mut chat) => {
            chat.init()?;
            console_log!("VoiceChatter initialized successfully");

            // Store the VoiceChatter instance globally so it doesn't get dropped
            // This is a simple approach - in a more complex app you'd use a better state management pattern
            std::mem::forget(chat);

            Ok(())
        }
        Err(e) => {
            console_log!("Failed to initialize VoiceChatter: {:?}", e);
            Err(e)
        }
    }
}