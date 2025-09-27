use crate::errors::AppError;
use crate::config::AudioConfig;
use hound::{WavReader, WavSpec, WavWriter, SampleFormat};
use std::path::Path;
use std::process::Command;
use tracing::{debug, error, warn};
use uuid::Uuid;

pub struct AudioHandler {
    use_espeak: bool,
    config: AudioConfig,
}

impl AudioHandler {
    fn sanitize_text(text: &str) -> String {
        text.chars()
            .filter(|c| {
                c.is_ascii_alphabetic() ||
                c.is_ascii_digit() ||
                c.is_ascii_whitespace() ||
                matches!(*c, '.' | ',' | '!' | '?' | ':' | ';' | '\'' | '"' | '-' | '(' | ')' | '[' | ']')
            })
            .collect::<String>()
            .trim()
            .to_string()
    }

    pub async fn new(config: &AudioConfig) -> Result<Self, AppError> {
        let use_espeak = Self::check_espeak_availability().await;
        if !use_espeak {
            warn!("eSpeak not available, will use system TTS fallback");
        }

        tokio::fs::create_dir_all("static/audio")
            .await
            .map_err(|e| AppError::Audio(format!("Failed to create audio directory: {}", e)))?;

        Ok(Self {
            use_espeak,
            config: config.clone(),
        })
    }

    async fn check_espeak_availability() -> bool {
        match Command::new("espeak").arg("--version").output() {
            Ok(output) => output.status.success(),
            Err(_) => {
                match Command::new("espeak-ng").arg("--version").output() {
                    Ok(output) => output.status.success(),
                    Err(_) => false,
                }
            }
        }
    }

    pub async fn generate_speech(&self, text: &str) -> Result<String, AppError> {
        let sanitized_text = Self::sanitize_text(text);

        if sanitized_text.trim().is_empty() {
            return Err(AppError::Audio("Cannot generate speech for empty text".to_string()));
        }

        if sanitized_text.len() > 5000 {
            return Err(AppError::Audio("Text too long for speech synthesis".to_string()));
        }

        let filename = format!("{}.wav", Uuid::new_v4());
        let file_path = format!("static/audio/{}", filename);

        if self.use_espeak {
            self.generate_with_espeak(text, &file_path).await?;
        } else {
            self.generate_with_system_tts(text, &file_path).await?;
        }

        self.compress_audio(&file_path).await?;

        debug!("Generated audio file: {}", filename);
        Ok(filename)
    }


    async fn generate_with_espeak(&self, text: &str, file_path: &str) -> Result<(), AppError> {
        let output = Command::new("espeak-ng")
            .args(&[
                "-s", "180",           // Speed: 150 words per minute
                "-p", &self.config.pitch,   // Pitch
                "-a", &self.config.amplitude, // Amplitude
                "-k", "30",            // Pitch increase for capital letters
                "-v", "mb-us2",        // Voice: English (non-commercial MBROLA License)
                "-w", file_path,       // Write to file
                text,
            ])
            .output()
            .or_else(|_| {
                Command::new("espeak")
                    .args(&[
                        "-s", "180",    // Speed: 150 words per minute
                        "-p", &self.config.pitch,   // Pitch
                        "-a", &self.config.amplitude, // Amplitude
                        "-k", "30",     // Pitch increase for capital letters
                        "-v", "mb-us2", // Voice: English (non-commercial MBROLA License)
                        "-w", file_path,
                        text,
                    ])
                    .output()
            })
            .map_err(|e| AppError::Audio(format!("Failed to execute espeak: {}", e)))?;

        if !output.status.success() {
            let error_msg = String::from_utf8_lossy(&output.stderr);
            error!("eSpeak failed: {}", error_msg);
            return Err(AppError::Audio(format!("eSpeak synthesis failed: {}", error_msg)));
        }

        Ok(())
    }

    async fn generate_with_system_tts(&self, text: &str, file_path: &str) -> Result<(), AppError> {
        #[cfg(target_os = "linux")]
        {
            let temp_file = format!("/tmp/{}.wav", Uuid::new_v4());

            let output = Command::new("spd-say")
                .args(&["-o", "pulse", "-w", text])
                .output()
                .or_else(|_| {
                    Command::new("festival")
                        .args(&["--tts"])
                        .arg(format!("(SayText \"{}\")", text))
                        .output()
                });

            match output {
                Ok(result) if result.status.success() => {
                    self.create_silence_wav(file_path).await?;
                    return Ok(());
                }
                _ => {}
            }
        }

        #[cfg(target_os = "macos")]
        {
            let output = Command::new("say")
                .args(&["-o", file_path, text])
                .output()
                .map_err(|e| AppError::Audio(format!("Failed to execute say: {}", e)))?;

            if !output.status.success() {
                let error_msg = String::from_utf8_lossy(&output.stderr);
                return Err(AppError::Audio(format!("macOS say failed: {}", error_msg)));
            }
            return Ok(());
        }

        warn!("No TTS system available, creating silence audio");
        self.create_silence_wav(file_path).await
    }

    async fn create_silence_wav(&self, file_path: &str) -> Result<(), AppError> {
        let spec = WavSpec {
            channels: 1,
            sample_rate: self.config.sample_rate,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };

        let mut writer = WavWriter::create(file_path, spec)
            .map_err(|e| AppError::Audio(format!("Failed to create WAV file: {}", e)))?;

        for _ in 0..(spec.sample_rate * 2) {
            writer.write_sample(0i16)
                .map_err(|e| AppError::Audio(format!("Failed to write audio sample: {}", e)))?;
        }

        writer.finalize()
            .map_err(|e| AppError::Audio(format!("Failed to finalize WAV file: {}", e)))?;

        Ok(())
    }

    async fn compress_audio(&self, file_path: &str) -> Result<(), AppError> {
        if !Path::new(file_path).exists() {
            return Err(AppError::Audio("Audio file not found for compression".to_string()));
        }

        let mut reader = WavReader::open(file_path)
            .map_err(|e| AppError::Audio(format!("Failed to read WAV file: {}", e)))?;

        let spec = reader.spec();

        if spec.sample_rate <= self.config.sample_rate && spec.bits_per_sample <= 16 {
            debug!("Audio file already compressed, skipping");
            return Ok(());
        }

        let new_spec = WavSpec {
            channels: spec.channels.min(2),
            sample_rate: spec.sample_rate.min(self.config.sample_rate),
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };

        let compressed_path = file_path.replace(".wav", "_compressed.wav");
        let mut writer = WavWriter::create(&compressed_path, new_spec)
            .map_err(|e| AppError::Audio(format!("Failed to create compressed file: {}", e)))?;

        match spec.sample_format {
            SampleFormat::Float => {
                for sample_result in reader.samples::<f32>() {
                    let sample = sample_result
                        .map_err(|e| AppError::Audio(format!("Failed to read sample: {}", e)))?;
                    let int_sample = (sample * 32767.0) as i16;
                    writer.write_sample(int_sample)
                        .map_err(|e| AppError::Audio(format!("Failed to write sample: {}", e)))?;
                }
            }
            SampleFormat::Int => {
                match spec.bits_per_sample {
                    16 => {
                        for sample_result in reader.samples::<i16>() {
                            let sample = sample_result
                                .map_err(|e| AppError::Audio(format!("Failed to read sample: {}", e)))?;
                            writer.write_sample(sample)
                                .map_err(|e| AppError::Audio(format!("Failed to write sample: {}", e)))?;
                        }
                    }
                    24 | 32 => {
                        for sample_result in reader.samples::<i32>() {
                            let sample = sample_result
                                .map_err(|e| AppError::Audio(format!("Failed to read sample: {}", e)))?;
                            let normalized = (sample >> (spec.bits_per_sample - 16)) as i16;
                            writer.write_sample(normalized)
                                .map_err(|e| AppError::Audio(format!("Failed to write sample: {}", e)))?;
                        }
                    }
                    _ => {
                        return Err(AppError::Audio(format!("Unsupported bit depth: {}", spec.bits_per_sample)));
                    }
                }
            }
        }

        writer.finalize()
            .map_err(|e| AppError::Audio(format!("Failed to finalize compressed file: {}", e)))?;

        tokio::fs::rename(&compressed_path, file_path)
            .await
            .map_err(|e| AppError::Audio(format!("Failed to replace original file: {}", e)))?;

        debug!("Successfully compressed audio file: {}", file_path);
        Ok(())
    }

    pub async fn cleanup_old_files(&self) -> Result<(), AppError> {
        let audio_dir = "static/audio";
        let mut entries = tokio::fs::read_dir(audio_dir)
            .await
            .map_err(|e| AppError::Audio(format!("Failed to read audio directory: {}", e)))?;

        let cutoff_time = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() - 3600; // Remove files older than 1 hour

        while let Some(entry) = entries.next_entry()
            .await
            .map_err(|e| AppError::Audio(format!("Failed to read directory entry: {}", e)))?
        {
            let metadata = entry.metadata()
                .await
                .map_err(|e| AppError::Audio(format!("Failed to read file metadata: {}", e)))?;

            if let Ok(created) = metadata.created() {
                if let Ok(created_secs) = created.duration_since(std::time::UNIX_EPOCH) {
                    if created_secs.as_secs() < cutoff_time {
                        if let Err(e) = tokio::fs::remove_file(entry.path()).await {
                            warn!("Failed to remove old audio file {:?}: {}", entry.path(), e);
                        } else {
                            debug!("Removed old audio file: {:?}", entry.path());
                        }
                    }
                }
            }
        }

        Ok(())
    }
}