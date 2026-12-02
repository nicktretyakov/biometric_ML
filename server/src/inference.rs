use anyhow::{anyhow, Result};
use ndarray::Array4;
use ort::{
    environment::Environment,
    session::{builder::GraphOptimizationLevel, Session},
    value::Tensor,
};
use std::sync::{Arc, Mutex};

pub struct BiometricEngine {
    _env: Arc<Environment>,
    yolo_face_session: Mutex<Session>,
    fp_embedder_session: Mutex<Session>,
}

impl BiometricEngine {
    pub fn new(num_threads: usize) -> Result<Self> {
        let env = ort::init()
            .with_name("biometric_engine")
            .build()
            .map_err(|e| anyhow!("Ошибка инициализации ORT Environment: {}", e))?;

        let yolo_face_session = Session::builder(&env)
            .map_err(|e| anyhow!("Session builder error: {}", e))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("Optimization level error: {}", e))?
            .with_intra_threads(num_threads)
            .map_err(|e| anyhow!("Intra threads error: {}", e))?
            .commit_from_file("models/yolov8n-face.onnx")
            .map_err(|e| anyhow!("Не удалось загрузить yolov8n-face.onnx: {}", e))?;

        let fp_embedder_session = Session::builder(&env)
            .map_err(|e| anyhow!("Session builder error: {}", e))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("Optimization level error: {}", e))?
            .with_intra_threads(num_threads)
            .map_err(|e| anyhow!("Intra threads error: {}", e))?
            .commit_from_file("models/mobilenetv3-fingerprint.onnx")
            .map_err(|e| anyhow!("Не удалось загрузить mobilenetv3-fingerprint.onnx: {}", e))?;

        Ok(Self {
            _env: Arc::new(env),
            yolo_face_session: Mutex::new(yolo_face_session),
            fp_embedder_session: Mutex::new(fp_embedder_session),
        })
    }

    pub fn extract_features(
        &self,
        face_jpeg: &[u8],
        fp_raw_160x160: &[u8],
    ) -> Result<(f32, [f32; 128])> {
        // 1. Инференс YOLOv8n-face [1, 3, 640, 640]
        let face_array = self.preprocess_face(face_jpeg, 640, 640)?;
        let face_tensor = Tensor::from_array(face_array)
            .map_err(|e| anyhow!("Ошибка создания тензора лица: {}", e))?;

        let face_confidence = {
            let mut session = self
                .yolo_face_session
                .lock()
                .map_err(|_| anyhow!("Mutex poisoned (yolo)"))?;
            let face_outputs = session
                .run(ort::inputs![face_tensor])
                .map_err(|e| anyhow!("Ошибка инференса YOLOv8: {}", e))?;
            let (_shape, face_preds) = face_outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("Ошибка извлечения тензора YOLOv8: {}", e))?;
            face_preds.iter().cloned().fold(0.0_f32, f32::max)
        };

        // 2. Инференс MobileNetV3 [1, 3, 224, 224] -> эмбеддинг [128]
        let fp_array = self.preprocess_fingerprint(fp_raw_160x160, 160, 160)?;
        let fp_tensor = Tensor::from_array(fp_array)
            .map_err(|e| anyhow!("Ошибка создания тензора отпечатка: {}", e))?;

        let mut embedding = [0.0_f32; 128];
        {
            let mut session = self
                .fp_embedder_session
                .lock()
                .map_err(|_| anyhow!("Mutex poisoned (mobilenet)"))?;
            let fp_outputs = session
                .run(ort::inputs![fp_tensor])
                .map_err(|e| anyhow!("Ошибка инференса MobileNetV3: {}", e))?;
            let (_shape, fp_slice) = fp_outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("Ошибка извлечения тензора MobileNetV3: {}", e))?;

            if fp_slice.len() != 128 {
                return Err(anyhow!(
                    "Ожидался вектор длины 128, получено {}",
                    fp_slice.len()
                ));
            }
            embedding.copy_from_slice(fp_slice);
        }

        // L2-нормализация вектора
        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1e-6 {
            for val in &mut embedding {
                *val /= norm;
            }
        }

        Ok((face_confidence, embedding))
    }

    pub fn cosine_similarity(emb_a: &[f32; 128], emb_b: &[f32; 128]) -> f32 {
        emb_a.iter().zip(emb_b.iter()).map(|(a, b)| a * b).sum()
    }

    fn preprocess_face(&self, bytes: &[u8], width: u32, height: u32) -> Result<Array4<f32>> {
        let img = image::load_from_memory(bytes)?.resize_exact(
            width,
            height,
            image::imageops::FilterType::Nearest,
        );
        let rgb = img.to_rgb8();
        let mut tensor = Array4::<f32>::zeros((1, 3, height as usize, width as usize));

        for (x, y, pixel) in rgb.enumerate_pixels() {
            tensor[[0, 0, y as usize, x as usize]] = pixel[0] as f32 / 255.0;
            tensor[[0, 1, y as usize, x as usize]] = pixel[1] as f32 / 255.0;
            tensor[[0, 2, y as usize, x as usize]] = pixel[2] as f32 / 255.0;
        }
        Ok(tensor)
    }

    fn preprocess_fingerprint(
        &self,
        raw_gray: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Array4<f32>> {
        let gray_img = image::GrayImage::from_raw(width, height, raw_gray.to_vec())
            .ok_or_else(|| anyhow!("Неверный размер буфера отпечатка"))?;

        let resized =
            image::imageops::resize(&gray_img, 224, 224, image::imageops::FilterType::Nearest);
        let mut tensor = Array4::<f32>::zeros((1, 3, 224, 224));

        for (x, y, pixel) in resized.enumerate_pixels() {
            let val = pixel[0] as f32 / 255.0;
            tensor[[0, 0, y as usize, x as usize]] = val;
            tensor[[0, 1, y as usize, x as usize]] = val;
            tensor[[0, 2, y as usize, x as usize]] = val;
        }
        Ok(tensor)
    }
}
