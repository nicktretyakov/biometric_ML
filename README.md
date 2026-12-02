# Rust WebRTC + WASM Biometric Verification System (v2)

Система потоковой мультимодальной биометрической верификации (лицо + отпечаток пальца) на базе Rust (Axum, WebRTC DataChannel, ONNX Runtime CPU) и клиентского WebAssembly.

## Исправления в v2
- Обновлен `server/src/inference.rs` под API `ort v2.0.0-rc.15` (`ort::session::Session`, `Tensor::from_array`, потокобезопасный `Mutex`).
- Версия `ndarray` в `server/Cargo.toml` синхронизирована с `ort` (`ndarray = "0.17"`).
- Устранено предупреждение компилятора `unused_mut` в `wasm/src/lib.rs`.

## Быстрый старт

### 1. Подготовка моделей ONNX
```bash
mkdir -p server/models
curl -L -o server/models/yolov8n-face.onnx \
  "https://huggingface.co/deepghs/yolo-face/resolve/1eb85df806aed8a6789c88dcf7194005aaed6fe2/yolov8n-face/model.onnx"

python3 scripts/export_fingerprint_onnx.py
mv models/mobilenetv3-fingerprint.onnx server/models/
```

### 2. Сборка WebAssembly
```bash
cd wasm
wasm-pack build --target web --release --out-dir ../client/pkg
cd ..
```

### 3. Запуск сервера (с моками OpenCV и libfprint по умолчанию)
```bash
cd server
cargo run --release
```

### 4. Запуск клиента
```bash
cd client
python3 -m http.server 8080
```
Откройте `http://localhost:8080` в браузере.
