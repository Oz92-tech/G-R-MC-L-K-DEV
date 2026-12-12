/** Lightweight browser webcam capture bridge -> Rust `/api/v1/live/push-frame` at 4 or 8 FPS. */

let activeStream: MediaStream | null = null;
let captureTimer: number | null = null;
let hiddenVideo: HTMLVideoElement | null = null;
let inFlight = false;

export async function startWebcamCapture(fps: number): Promise<void> {
  stopWebcamCapture();

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error("Tarayıcınız kamera erişimini (getUserMedia) desteklemiyor.");
  }

  const clampedFps = fps >= 6 ? 8 : 4;
  const stream = await navigator.mediaDevices.getUserMedia({
    video: {
      width: { ideal: 640 },
      height: { ideal: 360 },
      frameRate: { ideal: clampedFps },
    },
    audio: false,
  });

  activeStream = stream;
  const video = document.createElement("video");
  video.srcObject = stream;
  video.muted = true;
  video.playsInline = true;
  await video.play();
  hiddenVideo = video;

  const canvas = document.createElement("canvas");
  canvas.width = 640;
  canvas.height = 360;
  const ctx = canvas.getContext("2d");

  const intervalMs = Math.round(1000 / clampedFps);
  captureTimer = window.setInterval(() => {
    if (inFlight || !ctx || !hiddenVideo || hiddenVideo.readyState < 2) return;
    inFlight = true;
    ctx.drawImage(hiddenVideo, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          inFlight = false;
          return;
        }
        fetch("/api/v1/live/push-frame", {
          method: "POST",
          headers: { "Content-Type": "image/jpeg" },
          body: blob,
        })
          .catch(() => {})
          .finally(() => {
            inFlight = false;
          });
      },
      "image/jpeg",
      0.72
    );
  }, intervalMs);
}

export function stopWebcamCapture(): void {
  if (captureTimer !== null) {
    window.clearInterval(captureTimer);
    captureTimer = null;
  }
  if (hiddenVideo) {
    hiddenVideo.pause();
    hiddenVideo.srcObject = null;
    hiddenVideo = null;
  }
  if (activeStream) {
    for (const track of activeStream.getTracks()) {
      track.stop();
    }
    activeStream = null;
  }
  inFlight = false;
}

export function isWebcamActive(): boolean {
  return activeStream !== null;
}
