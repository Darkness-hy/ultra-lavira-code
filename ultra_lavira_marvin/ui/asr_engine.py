"""Optional local speech-to-text engine and streaming VAD/PTT segmenter.

Uses lazy `faster-whisper` with Silero ONNX VAD when enabled (`--asr`).
In `mock=True` mode, runs with zero ML dependencies (NumPy + stdlib only).
"""
from __future__ import annotations

import ctypes
import glob
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional, Union

import numpy as np

# ---------------------------------------------------------------------------
# Fast (<1 ms) standalone stop-command matcher (EN + ZH)
# ---------------------------------------------------------------------------

# Full-match standalone stop utterances so multi-clause steering instructions
# such as "Stop, grab the blue cup instead" or "hold the bag open" pass through
# to the planner rather than triggering an unconditional stop.
_STOP_STANDALONE_RE = re.compile(
    r"^(?:"
    r"(?:(?:hey|please|ok|okay)\s*,?\s*){0,2}"
    r"(?:emergency\s+stop|stop(?:\s+(?:it|now|moving|right\s+now|please))?|"
    r"freeze|halt|pause|abort|"
    r"hold(?:\s+(?:on|it|still|up|everything))?|"
    r"don['’]?t\s+move|do\s+not\s+move)"
    r"(?:\s*,?\s*(?:now|right\s+now|please))?"
    r"|"
    r"(?:(?:请|請|快|先|好|行|喂|给我|給我)\s*){0,2}"
    r"(?:停停|停下|停一下|停住|停止|停|别动|別動|不要动|不要動|先停|暂停|暫停|住手|急停|快停|马上停|立刻停)"
    r"(?:\s*(?:一下|吧|啊|呀|啦|了)){0,2}"
    r")[\s，,。.！!？?;；~～]*$",
    re.IGNORECASE,
)

# Common Whisper hallucinations on silence or microphone clicks.
_HALLUCINATION_EXACT = frozenset(
    {
        "",
        "thank you",
        "thank you.",
        "thank you very much",
        "thank you for watching",
        "thanks for watching",
        "thanks for watching.",
        "you",
        "you.",
        "bye",
        "bye.",
        "bye-bye",
        "okay",
        "okay.",
        "ok",
        "ok.",
        "oh",
        "hmm",
        "huh",
        "um",
        "uh",
    }
)

_HALLUCINATION_SUBSTR = (
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "like and subscribe",
    "subtitles by",
)

# When language is auto-detected (default_language is None), keep English and
# Chinese transcripts and drop spurious foreign-script noise hallucinations.
_AUTO_ALLOWED_LANGUAGES = frozenset({"en", "zh", "yue"})

_AUTO_FORBIDDEN_SCRIPT_RE = re.compile(
    r"[\u0370-\u03FF"  # Greek
    r"\u0400-\u04FF"   # Cyrillic
    r"\u0590-\u06FF"   # Hebrew & Arabic
    r"\u0900-\u0DFF"   # Devanagari & Indic
    r"\u0E00-\u0FFF"   # Thai, Lao & Tibetan
    r"\u1100-\u11FF"   # Hangul Jamo
    r"\u3040-\u30FF"   # Hiragana & Katakana
    r"\uAC00-\uD7AF]"  # Hangul Syllables
)


def is_stop_command(text: str) -> bool:
    """Return True if `text` is a standalone immediate stop utterance."""
    if not text:
        return False
    cleaned = str(text).strip()
    if not cleaned:
        return False
    return _STOP_STANDALONE_RE.fullmatch(cleaned) is not None


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class ASRResult:
    text: str
    language: str
    latency_ms: float
    confidence: float
    is_stop: bool
    audio_duration_s: float
    backend: str = "faster-whisper"


@dataclass
class SegmenterUpdate:
    vad_level: float
    is_speaking: bool
    committed_pcm: Optional[bytes] = None
    audio_duration_s: float = 0.0


# ---------------------------------------------------------------------------
# Audio helpers & SpeechSegmenter (VAD + Push-to-Talk)
# ---------------------------------------------------------------------------


def pcm16_bytes_to_float32(pcm_bytes: bytes) -> np.ndarray:
    """Convert raw 16-bit signed little-endian mono PCM bytes to float32 [-1, 1]."""
    if not pcm_bytes:
        return np.zeros(0, dtype=np.float32)
    n_bytes = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if n_bytes <= 0:
        return np.zeros(0, dtype=np.float32)
    arr = np.frombuffer(pcm_bytes[:n_bytes], dtype="<i2")
    return arr.astype(np.float32) / 32768.0


def float32_to_pcm16_bytes(audio: np.ndarray) -> bytes:
    """Convert float32 [-1, 1] mono audio to 16-bit signed little-endian PCM bytes."""
    clipped = np.clip(audio, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def _resample_to_16k(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Resample mono float32 audio to 16 kHz using pure NumPy interpolation."""
    if sample_rate == 16000 or samples.size == 0:
        return samples
    dst_len = max(1, int(round(samples.size * (16000.0 / float(sample_rate)))))
    x_old = np.linspace(0.0, 1.0, samples.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, dst_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


class SpeechSegmenter:
    """Streaming 16 kHz mono int16 PCM VAD + Push-to-Talk speech segmenter.

    Modes:
    - `"vad"`: Energy/RMS + adaptive noise-floor VAD with pre-roll and trailing
      silence commit (plus optional Silero ONNX speech verification).
    - `"ptt"`: Push-to-Talk buffer; accumulates audio while `ptt_active=True`
      and commits immediately upon `set_ptt(False)`.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        mode: str = "vad",
        silence_commit_ms: int = 650,
        min_speech_ms: int = 250,
        pre_roll_ms: int = 240,
        max_utterance_s: float = 10.0,
        rms_threshold: float = 0.018,
        noise_multiplier: float = 3.5,
        use_silero_gate: bool = False,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.mode = mode if mode in ("vad", "ptt") else "vad"
        self.silence_commit_ms = int(silence_commit_ms)
        self.min_speech_ms = int(min_speech_ms)
        self.pre_roll_ms = int(pre_roll_ms)
        self.max_utterance_s = float(max_utterance_s)
        self.rms_threshold = float(rms_threshold)
        self.noise_multiplier = float(noise_multiplier)
        self.use_silero_gate = bool(use_silero_gate)

        self._lock = threading.Lock()
        self._ptt_active = False
        self._in_speech = False
        self._speech_samples = 0
        self._silence_samples = 0
        self._noise_floor = 0.004
        self._smoothed_level = 0.0

        self._pre_roll: deque[bytes] = deque()
        self._pre_roll_bytes = 0
        self._max_pre_roll_bytes = int(self.sample_rate * (self.pre_roll_ms / 1000.0)) * 2
        self._max_utt_bytes = int(self.sample_rate * self.max_utterance_s) * 2

        self._utt_chunks: list[bytes] = []
        self._utt_bytes = 0

    @property
    def ptt_active(self) -> bool:
        with self._lock:
            return self._ptt_active

    def set_mode(self, mode: str) -> None:
        if mode not in ("vad", "ptt"):
            return
        with self._lock:
            if self.mode != mode:
                self.mode = mode
                self._reset_locked()

    def set_silence_commit_ms(self, silence_ms: int) -> int:
        clamped = max(150, min(1500, int(silence_ms)))
        with self._lock:
            self.silence_commit_ms = clamped
        return clamped

    def reset(self) -> None:
        with self._lock:
            self._reset_locked()

    def _reset_locked(self) -> None:
        self._ptt_active = False
        self._in_speech = False
        self._speech_samples = 0
        self._silence_samples = 0
        self._pre_roll.clear()
        self._pre_roll_bytes = 0
        self._utt_chunks.clear()
        self._utt_bytes = 0

    def set_ptt(self, active: bool) -> Optional[bytes]:
        """Toggle Push-to-Talk. Returns accumulated PCM immediately on release."""
        with self._lock:
            active = bool(active)
            if active:
                if not self._ptt_active:
                    self._ptt_active = True
                    self._in_speech = True
                    self._utt_chunks.clear()
                    self._utt_bytes = 0
                    for chunk in self._pre_roll:
                        self._utt_chunks.append(chunk)
                        self._utt_bytes += len(chunk)
                return None

            was_active = self._ptt_active
            self._ptt_active = False
            self._in_speech = False
            if not was_active or self._utt_bytes == 0:
                self._utt_chunks.clear()
                self._utt_bytes = 0
                return None
            pcm = b"".join(self._utt_chunks)
            self._utt_chunks.clear()
            self._utt_bytes = 0
            min_bytes = int(self.sample_rate * 0.06) * 2
            return pcm if len(pcm) >= min_bytes else None

    def flush(self) -> Optional[bytes]:
        """Force-commit any currently buffered speech."""
        with self._lock:
            if not self._utt_chunks:
                return None
            pcm = b"".join(self._utt_chunks)
            self._in_speech = False
            self._speech_samples = 0
            self._silence_samples = 0
            self._utt_chunks.clear()
            self._utt_bytes = 0
            min_bytes = int(self.sample_rate * (self.min_speech_ms / 1000.0)) * 2
            return pcm if len(pcm) >= min_bytes else None

    def _passes_silero_gate(self, pcm_bytes: bytes) -> bool:
        """Optional Silero ONNX speech verification on committed audio."""
        if not self.use_silero_gate:
            return True
        try:
            from faster_whisper.vad import VadOptions, get_speech_timestamps

            audio = pcm16_bytes_to_float32(pcm_bytes)
            if audio.size < 512:
                return True
            ts = get_speech_timestamps(
                audio,
                vad_options=VadOptions(
                    threshold=0.35,
                    min_speech_duration_ms=80,
                    min_silence_duration_ms=200,
                ),
                sampling_rate=self.sample_rate,
            )
            return len(ts) > 0
        except Exception:
            return True

    def feed_pcm(self, pcm_bytes: bytes) -> SegmenterUpdate:
        """Ingest a 16 kHz mono int16 PCM chunk and return VAD level + optional commit."""
        if not pcm_bytes:
            return SegmenterUpdate(vad_level=self._smoothed_level, is_speaking=self._in_speech)

        n_bytes = len(pcm_bytes) - (len(pcm_bytes) % 2)
        if n_bytes <= 0:
            return SegmenterUpdate(vad_level=self._smoothed_level, is_speaking=self._in_speech)

        chunk = pcm_bytes[:n_bytes]
        samples = pcm16_bytes_to_float32(chunk)
        n_samples = int(samples.size)
        rms = float(np.sqrt(np.mean(samples * samples) + 1e-12))
        norm_level = min(1.0, rms / 0.14)

        with self._lock:
            self._smoothed_level = 0.55 * norm_level + 0.45 * self._smoothed_level

            self._pre_roll.append(chunk)
            self._pre_roll_bytes += len(chunk)
            while self._pre_roll_bytes > self._max_pre_roll_bytes and self._pre_roll:
                dropped = self._pre_roll.popleft()
                self._pre_roll_bytes -= len(dropped)

            if self.mode == "ptt":
                if self._ptt_active:
                    self._utt_chunks.append(chunk)
                    self._utt_bytes += len(chunk)
                    if self._utt_bytes >= self._max_utt_bytes:
                        pcm = b"".join(self._utt_chunks)
                        self._utt_chunks.clear()
                        self._utt_bytes = 0
                        self._ptt_active = False
                        self._in_speech = False
                        dur = len(pcm) / (2.0 * self.sample_rate)
                        return SegmenterUpdate(
                            vad_level=round(self._smoothed_level, 4),
                            is_speaking=False,
                            committed_pcm=pcm,
                            audio_duration_s=dur,
                        )
                return SegmenterUpdate(
                    vad_level=round(self._smoothed_level, 4),
                    is_speaking=self._ptt_active,
                )

            onset_thresh = max(self.rms_threshold, self._noise_floor * self.noise_multiplier)
            offset_thresh = max(
                self.rms_threshold * 0.65,
                self._noise_floor * (self.noise_multiplier * 0.65),
            )
            is_voice = rms >= (offset_thresh if self._in_speech else onset_thresh)

            if not self._in_speech:
                if is_voice:
                    self._in_speech = True
                    self._speech_samples = n_samples
                    self._silence_samples = 0
                    self._utt_chunks = list(self._pre_roll)
                    self._utt_bytes = self._pre_roll_bytes
                else:
                    self._noise_floor = 0.96 * self._noise_floor + 0.04 * min(rms, 0.03)
                return SegmenterUpdate(
                    vad_level=round(self._smoothed_level, 4),
                    is_speaking=self._in_speech,
                )

            self._utt_chunks.append(chunk)
            self._utt_bytes += len(chunk)

            if is_voice:
                self._speech_samples += n_samples
                self._silence_samples = 0
            else:
                self._silence_samples += n_samples

            silence_limit = int(self.sample_rate * (self.silence_commit_ms / 1000.0))
            min_speech = int(self.sample_rate * (self.min_speech_ms / 1000.0))
            should_commit = (
                self._silence_samples >= silence_limit or self._utt_bytes >= self._max_utt_bytes
            )

            if should_commit:
                pcm = b"".join(self._utt_chunks)
                speech_samples = self._speech_samples
                self._in_speech = False
                self._speech_samples = 0
                self._silence_samples = 0
                self._utt_chunks.clear()
                self._utt_bytes = 0

                if speech_samples >= min_speech and self._passes_silero_gate(pcm):
                    dur = len(pcm) / (2.0 * self.sample_rate)
                    return SegmenterUpdate(
                        vad_level=round(self._smoothed_level, 4),
                        is_speaking=False,
                        committed_pcm=pcm,
                        audio_duration_s=dur,
                    )

            return SegmenterUpdate(
                vad_level=round(self._smoothed_level, 4),
                is_speaking=self._in_speech,
            )


# ---------------------------------------------------------------------------
# Optional CUDA shared-library helper for CTranslate2
# ---------------------------------------------------------------------------


def _preload_nvidia_libs_for_ct2() -> None:
    """Help CTranslate2 locate cuBLAS/cuDNN bundled in Python environments."""
    try:
        import torch

        site_pkgs = os.path.abspath(os.path.join(os.path.dirname(torch.__file__), ".."))
        patterns = (
            os.path.join(site_pkgs, "nvidia", "cublas", "lib", "libcublas.so.*"),
            os.path.join(site_pkgs, "nvidia", "cublas", "lib", "libcublasLt.so.*"),
            os.path.join(site_pkgs, "nvidia", "cudnn", "lib", "libcudnn_ops.so.*"),
            os.path.join(site_pkgs, "nvidia", "cudnn", "lib", "libcudnn_cnn.so.*"),
            os.path.join(site_pkgs, "nvidia", "cudnn", "lib", "libcudnn.so.*"),
        )
        for pat in patterns:
            for so_path in sorted(glob.glob(pat)):
                if so_path.endswith(".so.9") or so_path.endswith(".so.12"):
                    try:
                        ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        pass
    except Exception:
        pass


# ---------------------------------------------------------------------------
# LocalASREngine (lazy faster-whisper + Silero ONNX VAD + zero-dep mock mode)
# ---------------------------------------------------------------------------


class LocalASREngine:
    """Optional local speech-to-text engine (`faster-whisper` + Silero ONNX VAD).

    When `mock=True` (or `LAVIRA_ASR_MOCK=1`), works with zero ML dependencies
    for offline development and automated tests.
    """

    def __init__(
        self,
        model_size: Optional[str] = None,
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
        mock: Optional[bool] = None,
        vad_filter: bool = True,
        default_language: Optional[str] = None,
        auto_load: bool = True,
        warmup_on_load: bool = True,
    ) -> None:
        env_mock = os.environ.get("LAVIRA_ASR_MOCK", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        self.mock = env_mock if mock is None else bool(mock)
        self.model_size = model_size or os.environ.get("LAVIRA_ASR_MODEL", "small")
        self.device = device or os.environ.get("LAVIRA_ASR_DEVICE", "auto")
        self.compute_type = compute_type or os.environ.get("LAVIRA_ASR_COMPUTE", "auto")
        self.vad_filter = bool(vad_filter)
        env_lang = os.environ.get("LAVIRA_ASR_LANG", "").strip().lower() or None
        self.default_language = default_language if default_language is not None else env_lang

        self._lock = threading.Lock()
        self._model = None
        self._backend = "mock" if self.mock else "faster-whisper"
        self._loaded = False
        self._load_ms = 0.0
        self._mock_queue: deque[str] = deque()

        if auto_load:
            self.load(warmup=warmup_on_load)

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def load_ms(self) -> float:
        return self._load_ms

    def set_mock_next(self, text: str) -> None:
        """Queue a deterministic transcript for the next mock `transcribe()` call."""
        with self._lock:
            self._mock_queue.append(str(text))

    def _resolve_device_and_compute(self) -> tuple[str, str]:
        dev = self.device
        if dev == "auto":
            try:
                import ctranslate2

                dev = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
            except Exception:
                dev = "cpu"
        ctype = self.compute_type
        if ctype == "auto":
            ctype = "float16" if dev == "cuda" else "int8"
        return dev, ctype

    def load(self, warmup: bool = True) -> None:
        """Load the local faster-whisper model (offline cache first, then Hub)."""
        with self._lock:
            if self._loaded:
                return
            t0 = time.perf_counter()
            if self.mock:
                self._backend = "mock"
                self._loaded = True
                self._load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return

            dev, ctype = self._resolve_device_and_compute()
            if dev == "cuda":
                _preload_nvidia_libs_for_ct2()

            from faster_whisper import WhisperModel

            self.device = dev
            self.compute_type = ctype

            try:
                self._model = WhisperModel(
                    self.model_size,
                    device=dev,
                    compute_type=ctype,
                    local_files_only=True,
                )
            except Exception:
                self._model = WhisperModel(
                    self.model_size,
                    device=dev,
                    compute_type=ctype,
                    local_files_only=False,
                )

            self._backend = f"faster-whisper:{self.model_size}:{dev}:{ctype}"
            self._loaded = True
            self._load_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if warmup:
            self.warmup()

    def warmup(self) -> float:
        """Warm up Silero VAD ONNX and Whisper inference kernels."""
        if self.mock:
            return 0.0
        if not self._loaded:
            self.load(warmup=False)
        t0 = time.perf_counter()
        dummy = np.zeros(8000, dtype=np.float32)
        self.transcribe(dummy, sample_rate=16000)
        with self._lock:
            if self._model is not None:
                segs, _ = self._model.transcribe(
                    dummy,
                    beam_size=1,
                    temperature=0.0,
                    vad_filter=False,
                    condition_on_previous_text=False,
                    without_timestamps=True,
                )
                for _ in segs:
                    pass
        return round((time.perf_counter() - t0) * 1000.0, 2)

    def close(self) -> None:
        """Release underlying CTranslate2 model."""
        with self._lock:
            self._model = None
            self._loaded = False

    def _clean_transcript(
        self,
        text: str,
        rms: float,
        detected_lang: Optional[str] = None,
        explicit_lang: Optional[str] = None,
    ) -> str:
        cleaned = text.strip()
        if not cleaned or rms < 0.004:
            return ""
        if explicit_lang is None:
            if detected_lang and detected_lang.lower() not in _AUTO_ALLOWED_LANGUAGES:
                return ""
            if _AUTO_FORBIDDEN_SCRIPT_RE.search(cleaned):
                return ""
        low = cleaned.lower().strip(" .,!?;:\"'`()[]。，！？；：“”‘’（）【】")
        if not low or cleaned in _HALLUCINATION_EXACT or low in _HALLUCINATION_EXACT:
            return ""
        for sub in _HALLUCINATION_SUBSTR:
            if sub in low:
                return ""
        return cleaned

    def transcribe(
        self,
        audio: Union[bytes, bytearray, np.ndarray],
        sample_rate: int = 16000,
        language: Optional[str] = None,
    ) -> ASRResult:
        """Transcribe a single utterance (16 kHz PCM16 bytes or float32 ndarray)."""
        if not self._loaded:
            self.load(warmup=False)

        if isinstance(audio, (bytes, bytearray)):
            samples = pcm16_bytes_to_float32(bytes(audio))
        else:
            samples = np.asarray(audio, dtype=np.float32).reshape(-1)

        if sample_rate != 16000 and samples.size > 0:
            samples = _resample_to_16k(samples, int(sample_rate))

        dur_s = float(samples.size) / 16000.0
        if samples.size == 0:
            return ASRResult(
                text="",
                language=language or "unknown",
                latency_ms=0.0,
                confidence=0.0,
                is_stop=False,
                audio_duration_s=0.0,
                backend=self._backend,
            )

        rms = float(np.sqrt(np.mean(samples * samples) + 1e-12))
        t0 = time.perf_counter()

        if self.mock:
            with self._lock:
                queued = self._mock_queue.popleft() if self._mock_queue else None
            if queued is not None:
                text = queued
            elif rms < 0.002:
                text = ""
            else:
                # Deterministic frequency-tagged mock for automated PCM tests:
                # ~880 Hz tone -> "stop"; other audible tones -> neutral command.
                window = samples[: min(samples.size, 4096)]
                fft = np.abs(np.fft.rfft(window))
                freqs = np.fft.rfftfreq(window.size, d=1.0 / 16000.0)
                peak_hz = float(freqs[int(np.argmax(fft))]) if fft.size > 0 else 0.0
                if 780.0 <= peak_hz <= 980.0:
                    text = "stop"
                else:
                    text = "move the object to the center"
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return ASRResult(
                text=text,
                language=language or "en",
                latency_ms=round(dt_ms, 2),
                confidence=0.99 if text else 0.0,
                is_stop=is_stop_command(text),
                audio_duration_s=round(dur_s, 3),
                backend="mock",
            )

        if rms < 0.004:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return ASRResult(
                text="",
                language=language or "unknown",
                latency_ms=round(dt_ms, 2),
                confidence=0.0,
                is_stop=False,
                audio_duration_s=round(dur_s, 3),
                backend=self._backend,
            )

        req_lang = language if language is not None else self.default_language
        with self._lock:
            segments, info = self._model.transcribe(
                samples,
                language=req_lang,
                task="transcribe",
                beam_size=5,
                best_of=5,
                temperature=0.0,
                vad_filter=self.vad_filter,
                vad_parameters=(
                    {
                        "threshold": 0.50,
                        "min_speech_duration_ms": 120,
                        "min_silence_duration_ms": 250,
                        "speech_pad_ms": 150,
                    }
                    if self.vad_filter
                    else None
                ),
                no_speech_threshold=0.6,
                log_prob_threshold=-1.0,
                compression_ratio_threshold=2.4,
                condition_on_previous_text=False,
                without_timestamps=True,
            )
            parts: list[str] = []
            logprobs: list[float] = []
            for seg in segments:
                nsp = getattr(seg, "no_speech_prob", None)
                alp = getattr(seg, "avg_logprob", None)
                cr = getattr(seg, "compression_ratio", None)
                if nsp is not None and float(nsp) > 0.6:
                    continue
                if alp is not None and float(alp) < -1.0:
                    continue
                if cr is not None and float(cr) > 2.4:
                    continue
                if seg.text:
                    parts.append(seg.text)
                if alp is not None:
                    logprobs.append(float(alp))

        dt_ms = (time.perf_counter() - t0) * 1000.0
        raw_text = "".join(parts).strip()
        lang = (getattr(info, "language", None) or (req_lang or "unknown")).lower()
        lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
        text = self._clean_transcript(raw_text, rms, detected_lang=lang, explicit_lang=req_lang)
        if lang == "yue":
            lang = "zh"
        if logprobs and text:
            conf = float(np.clip(np.exp(float(np.mean(logprobs))), 0.0, 1.0))
        else:
            conf = lang_prob if text else 0.0

        return ASRResult(
            text=text,
            language=lang,
            latency_ms=round(dt_ms, 2),
            confidence=round(conf, 3),
            is_stop=is_stop_command(text),
            audio_duration_s=round(dur_s, 3),
            backend=self._backend,
        )
