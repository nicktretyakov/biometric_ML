#[cfg(feature = "real-opencv")]
pub fn process_face(image_bytes: &[u8]) -> bool {
    use opencv::{
        core::{Mat, Size, Vector},
        imgcodecs, imgproc,
        objdetect::CascadeClassifier,
        prelude::*,
    };

    let buf = Vector::from_slice(image_bytes);
    let Ok(img) = imgcodecs::imdecode(&buf, imgcodecs::IMREAD_COLOR) else {
        return false;
    };
    if img.empty() {
        return false;
    }

    let mut gray = Mat::default();
    if imgproc::cvt_color(&img, &mut gray, imgproc::COLOR_BGR2GRAY, 0).is_err() {
        return false;
    }

    let Ok(mut face_detector) =
        CascadeClassifier::new("models/haarcascade_frontalface_default.xml")
    else {
        return false;
    };

    let mut faces = Vector::new();
    let _ = face_detector.detect_multi_scale(
        &gray,
        &mut faces,
        1.1,
        3,
        0,
        Size::new(60, 60),
        Size::default(),
    );

    !faces.is_empty()
}

#[cfg(feature = "mock-opencv")]
pub fn process_face(image_bytes: &[u8]) -> bool {
    let Ok(img) = image::load_from_memory(image_bytes) else {
        return false;
    };
    let luma = img.to_luma8();
    let total_pixels = (luma.width() * luma.height()) as u64;
    if total_pixels == 0 {
        return false;
    }
    let avg_brightness: u64 = luma.pixels().map(|p| p.0[0] as u64).sum::<u64>() / total_pixels;
    avg_brightness > 15 && avg_brightness < 245
}

#[cfg(feature = "real-fprint")]
pub fn process_fingerprint(fp_bytes: &[u8]) -> bool {
    #[link(name = "fprint-2")]
    extern "C" {
        fn fp_print_verify_raw(
            template_a: *const u8,
            len_a: usize,
            template_b: *const u8,
            len_b: usize,
        ) -> i32;
    }

    if fp_bytes.is_empty() {
        return false;
    }

    let stored_template_stub: [u8; 4] = [0xDE, 0xAD, 0xBE, 0xEF];
    unsafe {
        let match_score = fp_print_verify_raw(
            fp_bytes.as_ptr(),
            fp_bytes.len(),
            stored_template_stub.as_ptr(),
            stored_template_stub.len(),
        );
        match_score == 1
    }
}

#[cfg(feature = "mock-fprint")]
pub fn process_fingerprint(fp_bytes: &[u8]) -> bool {
    const EXPECTED_LEN: usize = 160 * 160;
    if fp_bytes.len() != EXPECTED_LEN {
        eprintln!(
            "[Mock FPrint] Неверный размер буфера: {} байт (ожидалось {})",
            fp_bytes.len(),
            EXPECTED_LEN
        );
        return false;
    }

    let mut ridge_transitions = 0usize;
    for row in fp_bytes.chunks_exact(160) {
        for window in row.windows(2) {
            if window[0].abs_diff(window[1]) > 18 {
                ridge_transitions += 1;
            }
        }
    }

    ridge_transitions > 1500
}
