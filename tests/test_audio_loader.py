from __future__ import annotations

import hashlib

import numpy as np
import soundfile as sf

from app.audio.loader import load_audio_summary


def test_streamed_summary_reports_audio_properties_without_changing_source(tmp_path):
    sample_rate = 8000
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    left = 0.5 * np.sin(2 * np.pi * 440 * time)
    right = left.copy()
    audio = np.column_stack((left, right))
    path = tmp_path / "tone.wav"
    sf.write(path, audio, sample_rate, subtype="PCM_16")
    before = hashlib.sha256(path.read_bytes()).digest()

    summary = load_audio_summary(path, waveform_bins=100)

    after = hashlib.sha256(path.read_bytes()).digest()
    assert before == after
    assert summary.duration_seconds == 1.0
    assert summary.sample_rate == sample_rate
    assert summary.channels == 2
    assert summary.bit_depth == 16
    assert summary.stereo_correlation is not None
    assert summary.stereo_correlation > 0.999
    assert -10.0 < summary.rms_dbfs < -5.0
    assert len(summary.waveform_min) == 100


def test_mono_summary_has_no_stereo_correlation(tmp_path):
    path = tmp_path / "mono.flac"
    sf.write(path, np.zeros(4000, dtype=np.float32), 4000, subtype="PCM_16")

    summary = load_audio_summary(path)

    assert summary.channels == 1
    assert summary.stereo_correlation is None
    assert summary.rms_dbfs == float("-inf")
    assert summary.peak_dbfs == float("-inf")
