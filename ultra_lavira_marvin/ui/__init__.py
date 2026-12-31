"""Interactive Web HUD, REST/WS server, and optional local ASR for Marvin Pro."""
from __future__ import annotations

from ultra_lavira_marvin.ui.asr_engine import (
    ASRResult,
    LocalASREngine,
    SegmenterUpdate,
    SpeechSegmenter,
    is_stop_command,
)
from ultra_lavira_marvin.ui.server import (
    BrowserTTSBackend,
    MarvinHUDServer,
    NullTTSBackend,
    TTSAudio,
    TTSBackend,
)

__all__ = [
    "ASRResult",
    "BrowserTTSBackend",
    "LocalASREngine",
    "MarvinHUDServer",
    "NullTTSBackend",
    "SegmenterUpdate",
    "SpeechSegmenter",
    "TTSAudio",
    "TTSBackend",
    "is_stop_command",
]
