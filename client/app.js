import initWasm, { pack_biometric_frame, unpack_server_response } from './pkg/biometric_wasm.js';
import { FingerprintScanner } from './scanner.js';

const SERVER_URL = 'http://localhost:3000/webrtc/offer';
const MAX_BUFFER_BYTES = 65536;

const scanner = new FingerprintScanner();
let frameCounter = 0n;
let dataChannel = null;
let isStreaming = false;
let enrollNextFrame = false;

const fpCanvas = document.getElementById('fpPreview');
const fpCtx = fpCanvas.getContext('2d');
const touchBtn = document.getElementById('touchFingerBtn');
const enrollBtn = document.getElementById('enrollBtn');
const startBtn = document.getElementById('startStreamBtn');

document.getElementById('connectMockBtn').addEventListener('click', async () => {
    await scanner.connectMock(1.42);
    document.getElementById('scannerStatus').textContent = 'Mock-сканер активен';
    startBtn.disabled = false;
    touchBtn.disabled = false;
});

document.getElementById('connectUsbBtn').addEventListener('click', async () => {
    try {
        await scanner.connectWebUSB();
        document.getElementById('scannerStatus').textContent = 'WebUSB сканер подключен';
        startBtn.disabled = false;
    } catch (e) {
        alert('Ошибка WebUSB: ' + e.message);
    }
});

document.getElementById('connectHidBtn').addEventListener('click', async () => {
    try {
        await scanner.connectWebHID();
        document.getElementById('scannerStatus').textContent = 'WebHID сканер подключен';
        startBtn.disabled = false;
    } catch (e) {
        alert('Ошибка WebHID: ' + e.message);
    }
});

touchBtn.addEventListener('mousedown', () => scanner.setMockFingerPressed(true));
touchBtn.addEventListener('mouseup', () => scanner.setMockFingerPressed(false));
touchBtn.addEventListener('mouseleave', () => scanner.setMockFingerPressed(false));

enrollBtn.addEventListener('click', () => {
    enrollNextFrame = true;
});

document.getElementById('impostorCheckbox').addEventListener('change', (e) => {
    scanner.mockUserSeed = e.target.checked ? 9.87 : 1.42;
});

function renderFingerprintPreview(grayBytes) {
    if (grayBytes.length !== 160 * 160) return;
    const imgData = fpCtx.createImageData(160, 160);
    for (let i = 0; i < grayBytes.length; i++) {
        const val = grayBytes[i];
        const idx = i * 4;
        imgData.data[idx] = val;
        imgData.data[idx + 1] = val;
        imgData.data[idx + 2] = val;
        imgData.data[idx + 3] = 255;
    }
    fpCtx.putImageData(imgData, 0, 0);
}

startBtn.addEventListener('click', async () => {
    await initWasm();

    const video = document.getElementById('webcam');
    const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 320, height: 320, facingMode: 'user' },
        audio: false
    });
    video.srcObject = stream;
    await video.play();

    const canvas = document.createElement('canvas');
    canvas.width = 320;
    canvas.height = 320;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });

    const pc = new RTCPeerConnection();
    dataChannel = pc.createDataChannel('biometric', {
        ordered: false,
        maxRetransmits: 0
    });
    dataChannel.binaryType = 'arraybuffer';

    dataChannel.onopen = () => {
        isStreaming = true;
        enrollBtn.disabled = false;
        processLoop(video, ctx);
    };

    dataChannel.onmessage = (event) => {
        const result = JSON.parse(unpack_server_response(new Uint8Array(event.data)));
        const statusEl = document.getElementById('verifyStatus');
        if (result.action === 'enrolled') {
            statusEl.innerHTML = `<strong>Статус:</strong> Пользователь зарегистрирован (Кадр #${result.frame_id})`;
            statusEl.style.color = 'blue';
        } else if (result.success) {
            statusEl.innerHTML = `<strong>Статус:</strong> ДОСТУП РАЗРЕШЕН (Сходство: ${result.similarity.toFixed(3)}, Кэш: ${result.cached})`;
            statusEl.style.color = 'green';
        } else {
            statusEl.innerHTML = `<strong>Статус:</strong> Отказ (${result.error || 'Сходство: ' + result.similarity.toFixed(3)})`;
            statusEl.style.color = 'red';
        }
    };

    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);
    await new Promise((r) => {
        if (pc.iceGatheringState === 'complete') r();
        else pc.onicegatheringstatechange = () => pc.iceGatheringState === 'complete' && r();
    });

    const resp = await fetch(SERVER_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            session_id: crypto.randomUUID(),
            offer_sdp: pc.localDescription.sdp
        })
    });

    const { answer_sdp } = await resp.json();
    await pc.setRemoteDescription({ type: 'answer', sdp: answer_sdp });
});

function processLoop(video, ctx) {
    if (!isStreaming) return;

    if (dataChannel.readyState === 'open' && dataChannel.bufferedAmount < MAX_BUFFER_BYTES) {
        const fpBytes = scanner.consumeScan();
        if (fpBytes) {
            renderFingerprintPreview(fpBytes);
            ctx.drawImage(video, 0, 0, 320, 320);
            const imageData = ctx.getImageData(0, 0, 320, 320);
            const userId = document.getElementById('userIdInput').value.trim() || 'user_42';

            try {
                frameCounter += 1n;
                const packet = pack_biometric_frame(
                    frameCounter,
                    enrollNextFrame,
                    userId,
                    imageData,
                    fpBytes
                );
                dataChannel.send(packet);
                if (enrollNextFrame) enrollNextFrame = false;
            } catch (err) {
                console.debug('Кадр отбракован WASM:', err);
            }
        }
    }

    setTimeout(() => requestAnimationFrame(() => processLoop(video, ctx)), 180);
}
