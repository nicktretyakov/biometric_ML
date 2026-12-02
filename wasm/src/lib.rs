use image::{codecs::jpeg::JpegEncoder, ExtendedColorType, ImageEncoder};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;
use web_sys::ImageData;

#[derive(Serialize)]
enum PacketMode {
    Enroll,
    Verify,
}

#[derive(Serialize)]
struct StreamBiometricPacket {
    frame_id: u64,
    mode: PacketMode,
    user_id: String,
    face_jpeg: Vec<u8>,
    fingerprint_raw: Vec<u8>,
    wasm_checked: bool,
}

#[derive(Serialize, Deserialize)]
struct StreamVerificationResult {
    frame_id: u64,
    action: String,
    success: bool,
    similarity: f32,
    cached: bool,
    error: Option<String>,
}

#[wasm_bindgen]
pub fn validate_fingerprint_frame(raw_gray_pixels: &[u8]) -> bool {
    if raw_gray_pixels.len() < 1024 {
        return false;
    }

    let sum: u64 = raw_gray_pixels.iter().map(|&p| p as u64).sum();
    let mean = (sum / raw_gray_pixels.len() as u64) as i32;

    let variance: u64 = raw_gray_pixels
        .iter()
        .map(|&p| (p as i32 - mean).unsigned_abs() as u64)
        .sum::<u64>()
        / raw_gray_pixels.len() as u64;

    variance > 15
}

#[wasm_bindgen]
pub fn pack_biometric_frame(
    frame_id: u64,
    is_enroll: bool,
    user_id: String,
    image_data: ImageData,
    fingerprint_raw: Vec<u8>,
) -> Result<Vec<u8>, JsValue> {
    let width = image_data.width();
    let height = image_data.height();
    let rgba = image_data.data();

    if width < 160 || height < 160 {
        return Err(JsValue::from_str("Кадр лица слишком маленький"));
    }

    if !validate_fingerprint_frame(&fingerprint_raw) {
        return Err(JsValue::from_str("Палец не приложен или скан смазан"));
    }

    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    for chunk in rgba.chunks_exact(4) {
        rgb.push(chunk[0]);
        rgb.push(chunk[1]);
        rgb.push(chunk[2]);
    }

    let mut jpeg_buf = Vec::new();
    let encoder = JpegEncoder::new_with_quality(&mut jpeg_buf, 75);
    encoder
        .write_image(&rgb, width, height, ExtendedColorType::Rgb8)
        .map_err(|e| JsValue::from_str(&format!("JPEG error: {}", e)))?;

    let packet = StreamBiometricPacket {
        frame_id,
        mode: if is_enroll {
            PacketMode::Enroll
        } else {
            PacketMode::Verify
        },
        user_id,
        face_jpeg: jpeg_buf,
        fingerprint_raw,
        wasm_checked: true,
    };

    bincode::serialize(&packet).map_err(|e| JsValue::from_str(&format!("Bincode error: {}", e)))
}

#[wasm_bindgen]
pub fn unpack_server_response(raw_bytes: &[u8]) -> Result<String, JsValue> {
    let result: StreamVerificationResult = bincode::deserialize(raw_bytes)
        .map_err(|e| JsValue::from_str(&format!("Deserialize error: {}", e)))?;

    serde_json::to_string(&result)
        .map_err(|e| JsValue::from_str(&format!("JSON serialize error: {}", e)))
}
