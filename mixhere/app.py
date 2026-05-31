"""
MixHere - Audio Metadata & Watermark Remover
A clean, browser-based alternative to MMM with zero ffmpeg dependency issues.
"""

import os
import io
import uuid
import struct
import tempfile
from pathlib import Path
from flask import Flask, request, jsonify, send_file, render_template

# Audio processing
import numpy as np
from scipy import signal
import soundfile as sf
import mutagen
from mutagen.mp3 import MP3
from mutagen.id3 import ID3, ID3NoHeaderError
from mutagen.wave import WAVE
from mutagen.flac import FLAC

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB limit
UPLOAD_FOLDER = tempfile.mkdtemp()


# ─── Audio Processor ────────────────────────────────────────────────────────

class MixHereProcessor:
    """
    Handles metadata stripping and spectral cleaning.
    No ffmpeg required — uses soundfile + scipy + mutagen only.
    """

    def __init__(self, paranoid=False):
        self.paranoid = paranoid
        self.log = []

    def _info(self, msg):
        self.log.append({"type": "info", "msg": msg})

    def _ok(self, msg):
        self.log.append({"type": "ok", "msg": msg})

    def _warn(self, msg):
        self.log.append({"type": "warn", "msg": msg})

    # ── Metadata Stripping ──────────────────────────────────────────────────

    def strip_metadata(self, path: str) -> int:
        """Remove all metadata tags. Returns number of tags removed."""
        removed = 0
        ext = Path(path).suffix.lower()

        try:
            if ext == ".mp3":
                try:
                    tags = ID3(path)
                    count = len(tags.keys())
                    tags.delete()
                    tags.save(path)
                    removed += count
                    self._ok(f"Stripped {count} ID3 tags")
                except ID3NoHeaderError:
                    self._info("No ID3 header found")

                # Also strip APEv2 tags if present
                try:
                    audio = mutagen.File(path)
                    if audio and hasattr(audio, 'tags') and audio.tags:
                        audio.tags.delete(path)
                        removed += 1
                except Exception:
                    pass

            elif ext == ".wav":
                try:
                    audio = WAVE(path)
                    if audio.tags:
                        count = len(audio.tags.keys())
                        audio.tags.delete()
                        audio.save(path)
                        removed += count
                        self._ok(f"Stripped {count} RIFF/INFO tags")
                    else:
                        self._info("No WAV tags found")
                except Exception as e:
                    self._warn(f"WAV tag stripping: {e}")

            elif ext == ".flac":
                try:
                    audio = FLAC(path)
                    count = len(audio.tags.keys()) if audio.tags else 0
                    audio.clear()
                    audio.save(path)
                    removed += count
                    self._ok(f"Stripped {count} FLAC tags")
                except Exception as e:
                    self._warn(f"FLAC tag stripping: {e}")

            else:
                # Generic fallback
                try:
                    audio = mutagen.File(path)
                    if audio and audio.tags:
                        count = len(audio.tags.keys())
                        audio.tags.delete(path)
                        removed += count
                        self._ok(f"Stripped {count} generic tags")
                except Exception as e:
                    self._warn(f"Generic tag stripping: {e}")

        except Exception as e:
            self._warn(f"Metadata strip error: {e}")

        return removed

    # ── Spectral Cleaning ───────────────────────────────────────────────────

    def spectral_clean(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Apply spectral perturbation to disrupt watermark patterns."""
        self._info("Applying spectral cleaning...")

        # Work on each channel
        if audio.ndim == 1:
            return self._process_channel(audio, sr)
        else:
            result = np.zeros_like(audio)
            for i in range(audio.shape[1]):
                result[:, i] = self._process_channel(audio[:, i], sr)
            return result

    def _process_channel(self, channel: np.ndarray, sr: int) -> np.ndarray:
        """Process a single audio channel."""
        # FFT-based processing
        fft = np.fft.rfft(channel)
        freqs = np.fft.rfftfreq(len(channel), 1 / sr)

        # 1. Add subtle phase noise to disrupt phase-based watermarks
        phase_noise = np.random.uniform(-0.008, 0.008, len(fft))
        fft = fft * np.exp(1j * phase_noise)

        # 2. Paranoid: suppress suspicious narrow-band spikes
        if self.paranoid:
            magnitudes = np.abs(fft)
            mean_mag = np.mean(magnitudes)
            std_mag = np.std(magnitudes)
            spike_threshold = mean_mag + 4 * std_mag
            spike_mask = magnitudes > spike_threshold
            if np.any(spike_mask):
                count = np.sum(spike_mask)
                fft[spike_mask] *= 0.85  # attenuate, don't zero out
                self._info(f"Suppressed {count} spectral spikes")

        # 3. Subtle HF phase decorrelation (12-16kHz range)
        hf_mask = (freqs >= 12000) & (freqs <= 16000)
        if np.any(hf_mask):
            hf_noise = np.random.uniform(-0.015, 0.015, np.sum(hf_mask))
            fft[hf_mask] *= np.exp(1j * hf_noise)

        result = np.fft.irfft(fft, n=len(channel))

        # 4. Normalize RMS to original level
        orig_rms = np.sqrt(np.mean(channel ** 2))
        result_rms = np.sqrt(np.mean(result ** 2))
        if result_rms > 1e-10:
            result = result * (orig_rms / result_rms)

        # Clip to safe range
        result = np.clip(result, -1.0, 1.0)
        return result.astype(channel.dtype)

    def _paranoid_extra_passes(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Extra processing passes for paranoid mode."""
        self._info("Paranoid: running extra cleaning passes...")

        # Micro-timing jitter (sub-millisecond)
        jitter_samples = int(sr * 0.0003)  # 0.3ms
        if jitter_samples > 0:
            shift = np.random.randint(-jitter_samples, jitter_samples)
            if shift > 0:
                audio = np.concatenate([np.zeros((shift, *audio.shape[1:]), dtype=audio.dtype), audio[:-shift]])
            elif shift < 0:
                audio = np.concatenate([audio[-shift:], np.zeros((-shift, *audio.shape[1:]), dtype=audio.dtype)])

        # Gentle bandlimit flutter (very subtle amplitude variation)
        if audio.ndim == 1:
            flutter = 1.0 + np.random.uniform(-0.002, 0.002, len(audio))
            audio = (audio * flutter).astype(audio.dtype)
        else:
            flutter = 1.0 + np.random.uniform(-0.002, 0.002, audio.shape[0])
            audio = (audio * flutter[:, np.newaxis]).astype(audio.dtype)

        return audio

    # ── Main Process ────────────────────────────────────────────────────────

    def process(self, input_path: str, output_path: str) -> dict:
        """Full processing pipeline. Returns result summary."""
        self.log = []
        self._info(f"Processing: {Path(input_path).name}")
        tags_removed = 0
        patterns_suppressed = 0

        # Step 1: Strip metadata
        self._info("Stripping metadata...")
        tags_removed = self.strip_metadata(input_path)

        # Step 2: Load audio
        self._info("Loading audio data...")
        try:
            audio, sr = sf.read(input_path, always_2d=False, dtype='float32')
            self._ok(f"Loaded audio: {sr}Hz, {audio.shape}")
        except Exception as e:
            # Fallback: try loading as raw PCM or other format
            return {
                "success": False,
                "error": f"Could not read audio data: {e}. Try converting to WAV first.",
                "log": self.log
            }

        original_duration = len(audio) / sr

        # Step 3: Spectral cleaning
        self._info("Running spectral analysis...")
        audio = self.spectral_clean(audio, sr)

        # Step 4: Paranoid extra passes
        if self.paranoid:
            audio = self._paranoid_extra_passes(audio, sr)
            self._ok("Paranoid mode: extra passes complete")

        # Step 5: Save output
        self._info("Saving cleaned audio...")
        try:
            sf.write(output_path, audio, sr)
            self._ok("Audio saved successfully")
        except Exception as e:
            return {
                "success": False,
                "error": f"Could not save output: {e}",
                "log": self.log
            }

        output_size = os.path.getsize(output_path)

        return {
            "success": True,
            "tags_removed": tags_removed,
            "patterns_suppressed": patterns_suppressed,
            "duration": round(original_duration, 2),
            "sample_rate": sr,
            "output_size": output_size,
            "log": self.log
        }


# ─── Routes ─────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process():
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file uploaded"}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"success": False, "error": "Empty filename"}), 400

    paranoid = request.form.get("paranoid", "false").lower() == "true"
    ext = Path(file.filename).suffix.lower()

    if ext not in [".mp3", ".wav", ".flac", ".ogg", ".aiff", ".aif"]:
        return jsonify({"success": False, "error": f"Unsupported format: {ext}. Use MP3, WAV, FLAC, OGG, or AIFF."}), 400

    # Save uploaded file
    uid = str(uuid.uuid4())[:8]
    input_path = os.path.join(UPLOAD_FOLDER, f"input_{uid}{ext}")
    # Output always WAV (no ffmpeg needed)
    output_path = os.path.join(UPLOAD_FOLDER, f"mixhere_{uid}.wav")

    file.save(input_path)

    try:
        processor = MixHereProcessor(paranoid=paranoid)
        result = processor.process(input_path, output_path)

        if result["success"]:
            result["output_id"] = uid
            result["original_name"] = file.filename
        return jsonify(result)

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

    finally:
        # Clean up input
        try:
            os.remove(input_path)
        except Exception:
            pass


@app.route("/download/<uid>")
def download(uid):
    # Sanitize
    uid = uid.replace("/", "").replace("..", "")
    output_path = os.path.join(UPLOAD_FOLDER, f"mixhere_{uid}.wav")

    if not os.path.exists(output_path):
        return jsonify({"error": "File not found or expired"}), 404

    original_name = request.args.get("name", "audio")
    stem = Path(original_name).stem
    download_name = f"mixhere_{stem}.wav"

    response = send_file(
        output_path,
        as_attachment=True,
        download_name=download_name,
        mimetype="audio/wav"
    )

    # Clean up after sending
    @response.call_on_close
    def cleanup():
        try:
            os.remove(output_path)
        except Exception:
            pass

    return response


if __name__ == "__main__":
    print("\n🎵 MixHere is running!")
    print("   Open http://127.0.0.1:5000 in your browser\n")
    app.run(debug=False, host="127.0.0.1", port=5000)
