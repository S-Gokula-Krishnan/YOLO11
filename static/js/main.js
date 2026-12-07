let browserStream = null;
let browserInterval = null;
let isDetecting = false;

// DOM Elements
const browserVideo = document.getElementById('browser-cam-video');
const detectionCanvas = document.getElementById('detection-canvas');
const viewModeTitle = document.getElementById('view-mode-title');

const sliderConf = document.getElementById('slider-conf');
const sliderIoU = document.getElementById('slider-iou');
const valConf = document.getElementById('val-conf');
const valIoU = document.getElementById('val-iou');

const countGreen = document.getElementById('count-green');
const countRed = document.getElementById('count-red');
const countTotal = document.getElementById('count-total');
const valFps = document.getElementById('val-fps');
const valLatency = document.getElementById('val-latency');

async function startLiveWebcam() {
    try {
        browserStream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' }
        });
    } catch (err) {
        console.warn('Ideal webcam resolution failed, falling back to default constraint:', err);
        try {
            browserStream = await navigator.mediaDevices.getUserMedia({ video: true });
        } catch (err2) {
            alert('Webcam Access Denied/Error: ' + err2.message + '\n\nPlease click "Allow" on camera permissions in your browser address bar.');
            return;
        }
    }

    if (browserVideo) {
        browserVideo.srcObject = browserStream;
        try {
            await browserVideo.play();
        } catch (e) {
            console.log('Video play warning:', e);
        }
    }

    if (detectionCanvas) detectionCanvas.style.display = 'block';

    if (browserInterval) clearInterval(browserInterval);
    browserInterval = setInterval(captureAndDetectFrame, 60); // ~16 FPS live YOLOv11 detection loop
}

async function captureAndDetectFrame() {
    if (isDetecting || !browserVideo || !browserVideo.videoWidth || browserVideo.paused || browserVideo.ended) return;

    isDetecting = true;
    const ctx = detectionCanvas.getContext('2d');
    detectionCanvas.width = browserVideo.videoWidth;
    detectionCanvas.height = browserVideo.videoHeight;

    // Draw immediate camera frame onto canvas
    ctx.drawImage(browserVideo, 0, 0, detectionCanvas.width, detectionCanvas.height);
    const dataUrl = detectionCanvas.toDataURL('image/jpeg', 0.75);

    const startTime = Date.now();

    try {
        const response = await fetch('/api/detect_frame', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                image: dataUrl,
                conf: parseFloat(sliderConf.value),
                iou: parseFloat(sliderIoU.value)
            })
        });

        const resData = await response.json();
        if (resData.annotated_image) {
            const img = new Image();
            img.onload = () => {
                ctx.drawImage(img, 0, 0, detectionCanvas.width, detectionCanvas.height);
            };
            img.src = resData.annotated_image;

            updateCountsUI(resData.counts);
            if (valLatency) valLatency.innerText = resData.inference_time_ms + ' ms';

            const elapsed = Date.now() - startTime;
            if (valFps) valFps.innerText = (1000 / Math.max(elapsed, 1)).toFixed(1);
        }
    } catch (e) {
        console.error('Frame inference error:', e);
    } finally {
        isDetecting = false;
    }
}

function updateSettings() {
    if (valConf) valConf.innerText = Math.round(sliderConf.value * 100) + '%';
    if (valIoU) valIoU.innerText = Math.round(sliderIoU.value * 100) + '%';

    fetch('/api/settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            conf: parseFloat(sliderConf.value),
            iou: parseFloat(sliderIoU.value)
        })
    });
}

function updateCountsUI(counts) {
    if (!counts) return;
    if (countGreen) countGreen.innerText = counts['green gate'] || 0;
    if (countRed) countRed.innerText = counts['red gate'] || 0;
    if (countTotal) countTotal.innerText = counts['total'] || 0;
}

function toggleFullscreen() {
    const container = document.getElementById('video-container');
    if (!document.fullscreenElement) {
        container.requestFullscreen().catch(err => alert(err.message));
    } else {
        document.exitFullscreen();
    }
}

// Auto-start Laptop Webcam immediately when page loads
document.addEventListener('DOMContentLoaded', () => {
    startLiveWebcam();
});
