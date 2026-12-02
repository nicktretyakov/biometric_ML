export class FingerprintScanner {
    constructor() {
        this.device = null;
        this.mode = null;
        this.latestScan = null;
        this.isReading = false;
        this.mockFingerPressed = false;
        this.mockUserSeed = 1.42;
        this.mockTimer = null;
    }

    async connectMock(userSeed = 1.42) {
        this.mode = 'mock';
        this.mockUserSeed = userSeed;
        this.isReading = true;

        this.mockTimer = setInterval(() => {
            if (!this.isReading) return;
            this.latestScan = this._generateSyntheticFingerprint(
                160,
                160,
                this.mockFingerPressed,
                this.mockUserSeed
            );
        }, 100);
    }

    setMockFingerPressed(pressed) {
        this.mockFingerPressed = pressed;
    }

    _generateSyntheticFingerprint(width, height, isPressed, seed) {
        const buffer = new Uint8Array(width * height);
        if (!isPressed) {
            for (let i = 0; i < buffer.length; i++) {
                buffer[i] = 235 + Math.floor(Math.random() * 10);
            }
            return buffer;
        }

        const cx = width * (0.45 + (seed % 0.1));
        const cy = height * (0.50 + ((seed * 3) % 0.1));
        const ridgeFrequency = 0.48;

        for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
                const dx = (x - cx) * 1.15;
                const dy = (y - cy) * 0.85;
                const dist = Math.sqrt(dx * dx + dy * dy);
                const distortion = Math.sin(x * 0.06 + seed) * 4.0 + Math.cos(y * 0.06) * 4.0;
                const ridgeWave = Math.sin((dist + distortion) * ridgeFrequency);
                const normDist = dist / (width * 0.48);
                const vignette = Math.min(1.0, Math.max(0.0, (normDist - 0.75) * 4.0));
                const noise = (Math.random() - 0.5) * 24;
                let pixel = 128 + ridgeWave * 75 + noise;
                pixel = pixel * (1.0 - vignette) + 240 * vignette;
                buffer[y * width + x] = Math.max(0, Math.min(255, Math.floor(pixel)));
            }
        }
        return buffer;
    }

    async connectWebUSB(vendorIdFilter = null) {
        if (!navigator.usb) throw new Error('WebUSB не поддерживается');
        const filters = vendorIdFilter ? [{ vendorId: vendorIdFilter }] : [];
        this.device = await navigator.usb.requestDevice({ filters });
        await this.device.open();
        if (this.device.configuration === null) await this.device.selectConfiguration(1);
        const iface = this.device.configuration.interfaces[0];
        await this.device.claimInterface(iface.interfaceNumber);
        const endpointIn = iface.alternate.endpoints.find(
            (ep) => ep.direction === 'in' && ep.type === 'bulk'
        );
        if (!endpointIn) throw new Error('Не найден Bulk IN endpoint');

        this.mode = 'usb';
        this.isReading = true;
        this._readUsbLoop(endpointIn.endpointNumber);
    }

    async _readUsbLoop(endpointNumber) {
        const FRAME_SIZE = 25600;
        while (this.isReading && this.device.opened) {
            try {
                const result = await this.device.transferIn(endpointNumber, FRAME_SIZE);
                if (result.status === 'ok' && result.data?.byteLength > 0) {
                    this.latestScan = new Uint8Array(result.data.buffer);
                }
            } catch {
                await new Promise((r) => setTimeout(r, 200));
            }
        }
    }

    async connectWebHID(vendorIdFilter = null) {
        if (!navigator.hid) throw new Error('WebHID не поддерживается');
        const filters = vendorIdFilter ? [{ vendorId: vendorIdFilter }] : [];
        const devices = await navigator.hid.requestDevice({ filters });
        if (devices.length === 0) throw new Error('Устройство не выбрано');

        this.device = devices[0];
        await this.device.open();
        this.mode = 'hid';

        let frameBuffer = [];
        this.device.addEventListener('inputreport', (event) => {
            frameBuffer.push(...new Uint8Array(event.data.buffer));
            if (frameBuffer.length >= 25600) {
                this.latestScan = new Uint8Array(frameBuffer.slice(0, 25600));
                frameBuffer = [];
            }
        });
    }

    consumeScan() {
        const scan = this.latestScan;
        this.latestScan = null;
        return scan;
    }

    async disconnect() {
        this.isReading = false;
        if (this.mockTimer) clearInterval(this.mockTimer);
        if (this.device && this.device.opened) await this.device.close();
    }
}
