//! Zero-C++-header video & RTSP frame reader via FFmpeg rawvideo pipe.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};

use anyhow::{Context, Result};

use crate::types::RgbFrame;

pub struct FfmpegFrameReader {
    child: Child,
    stdout: ChildStdout,
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    frame_buf: Vec<u8>,
}

impl FfmpegFrameReader {
    /// Open any MP4/AVI/MOV file or RTSP/HTTP stream, scaled cleanly to `target_w x target_h`.
    pub fn open(source: &str, target_w: u32, target_h: u32, sample_fps: f32) -> Result<Self> {
        let ffmpeg_bin = discover_ffmpeg_binary()
            .context("FFmpeg binary not found in PATH, FFMPEG_BIN, or v1/.venv/Lib/site-packages/imageio_ffmpeg")?;

        let tw = target_w - (target_w % 2);
        let th = target_h - (target_h % 2);
        let fps = sample_fps.clamp(0.01, 30.0);
        let vf = format!("fps={:.4},scale={}:{}", fps, tw, th);

        let mut cmd = Command::new(&ffmpeg_bin);
        cmd.arg("-hide_banner").arg("-loglevel").arg("error");
        if source.starts_with("rtsp://") {
            cmd.arg("-rtsp_transport").arg("tcp");
        }
        cmd.arg("-i")
            .arg(source)
            .arg("-vf")
            .arg(vf)
            .arg("-f")
            .arg("rawvideo")
            .arg("-pix_fmt")
            .arg("rgb24")
            .arg("pipe:1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        let mut child = cmd
            .spawn()
            .with_context(|| format!("Failed to spawn ffmpeg for source: {}", source))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow::anyhow!("Failed to capture ffmpeg stdout"))?;

        Ok(Self {
            child,
            stdout,
            width: tw,
            height: th,
            fps,
            frame_buf: vec![0u8; (tw as usize) * (th as usize) * 3],
        })
    }

    pub fn read_next(&mut self) -> Option<RgbFrame> {
        match self.stdout.read_exact(&mut self.frame_buf) {
            Ok(()) => Some(RgbFrame::new(
                self.width,
                self.height,
                self.frame_buf.clone(),
            )),
            Err(_) => None,
        }
    }
}

impl Drop for FfmpegFrameReader {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub fn discover_ffmpeg_binary() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("FFMPEG_BIN") {
        let p = PathBuf::from(custom);
        if p.is_file() {
            return Some(p);
        }
    }

    // Check PATH
    if Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok()
    {
        return Some(PathBuf::from("ffmpeg"));
    }

    // Auto-discover imageio_ffmpeg binary inside sibling v1/.venv (zero manual install on Windows!)
    let candidates = [
        Path::new("../v1/.venv/Lib/site-packages/imageio_ffmpeg/binaries"),
        Path::new("v1/.venv/Lib/site-packages/imageio_ffmpeg/binaries"),
        Path::new("../../v1/.venv/Lib/site-packages/imageio_ffmpeg/binaries"),
    ];
    for dir in candidates {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for e in entries.flatten() {
                let p = e.path();
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    if name.starts_with("ffmpeg") && p.is_file() {
                        return Some(p);
                    }
                }
            }
        }
    }
    None
}

/// Probe total video duration in seconds using `ffmpeg -i` stderr output (zero ffprobe dependency).
pub fn probe_video_duration_sec(source: &str) -> Option<f32> {
    let ffmpeg_bin = discover_ffmpeg_binary()?;
    let output = Command::new(&ffmpeg_bin)
        .arg("-hide_banner")
        .arg("-i")
        .arg(source)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .ok()?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    // Parse "Duration: HH:MM:SS.xx"
    let marker = "Duration: ";
    let start = stderr.find(marker)? + marker.len();
    let token = stderr[start..].split(',').next()?.trim();
    let parts: Vec<&str> = token.split(':').collect();
    if parts.len() != 3 {
        return None;
    }
    let hrs: f32 = parts[0].parse().ok()?;
    let mins: f32 = parts[1].parse().ok()?;
    let secs: f32 = parts[2].parse().ok()?;
    let total = hrs * 3600.0 + mins * 60.0 + secs;
    if total.is_finite() && total > 0.0 {
        Some(total)
    } else {
        None
    }
}

/// Fast keyframe-seek single RGB frame extraction at `timestamp_sec` (enables 10-hour videos in seconds!).
pub fn read_frame_at_timestamp(
    source: &str,
    timestamp_sec: f32,
    target_w: u32,
    target_h: u32,
) -> Option<RgbFrame> {
    let ffmpeg_bin = discover_ffmpeg_binary()?;
    let tw = target_w - (target_w % 2);
    let th = target_h - (target_h % 2);
    let expected_len = (tw as usize) * (th as usize) * 3;
    let out = Command::new(&ffmpeg_bin)
        .arg("-hide_banner")
        .arg("-loglevel")
        .arg("error")
        .arg("-ss")
        .arg(format!("{:.2}", timestamp_sec.max(0.0)))
        .arg("-i")
        .arg(source)
        .arg("-frames:v")
        .arg("1")
        .arg("-vf")
        .arg(format!("scale={}:{}", tw, th))
        .arg("-f")
        .arg("rawvideo")
        .arg("-pix_fmt")
        .arg("rgb24")
        .arg("pipe:1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if out.stdout.len() >= expected_len {
        Some(RgbFrame::new(tw, th, out.stdout[..expected_len].to_vec()))
    } else {
        None
    }
}
