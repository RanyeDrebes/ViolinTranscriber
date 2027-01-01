import numpy as np
import pytest
import soundfile as sf

from app.audio.dsp import DSPSettings, process_audio
from app.separation.pipeline import SavedSeparation, load_saved_separations, process_saved_stem


def _tone_amplitude(samples: np.ndarray, sample_rate: int, frequency: float) -> float:
    time_axis = np.arange(len(samples), dtype=np.float64) / sample_rate
    reference = np.sin(2.0 * np.pi * frequency * time_axis)
    return float(2.0 * np.dot(samples.astype(np.float64), reference) / len(samples))


def test_frequency_filter_removes_low_tone_and_preserves_high_tone():
    sample_rate = 8000
    time_axis = np.arange(sample_rate * 2, dtype=np.float32) / sample_rate
    source = (np.sin(2 * np.pi * 100 * time_axis) + np.sin(2 * np.pi * 1000 * time_axis))[:, None]

    result = process_audio(
        source,
        sample_rate,
        DSPSettings(frequency_filter_enabled=True, low_cut_hz=500),
    )["Processed (DSP)"][:, 0]

    assert _tone_amplitude(result, sample_rate, 100) < 0.1
    assert _tone_amplitude(result, sample_rate, 1000) > 0.8


def test_hpss_returns_harmonic_and_percussive_parts_without_changing_length():
    sample_rate = 8000
    time_axis = np.arange(sample_rate, dtype=np.float32) / sample_rate
    source = (0.25 * np.sin(2 * np.pi * 440 * time_axis) + ((np.arange(len(time_axis)) % 800) == 0) * 0.5)
    source = source.astype(np.float32)[:, None]

    result = process_audio(source, sample_rate, DSPSettings(hpss_enabled=True))

    assert set(result) == {"Harmonic", "Percussive"}
    assert result["Harmonic"].shape == source.shape
    assert result["Percussive"].shape == source.shape
    assert np.allclose(result["Harmonic"] + result["Percussive"], source, atol=1e-5)


def test_mid_side_splits_stereo_and_rejects_mono():
    source = np.array([[1.0, -1.0], [0.5, 0.5], [-0.25, 0.75]], dtype=np.float32)

    result = process_audio(
        source,
        8000,
        DSPSettings(mid_side_enabled=True, phase_cancel_enabled=True),
    )

    assert np.allclose(result["Mid"][:, 0], [0.0, 0.5, 0.25])
    assert np.allclose(result["Side"][:, 0], [1.0, 0.0, -0.5])
    assert np.allclose(result["Center-cancelled (L-R)/2"][:, 0], [1.0, 0.0, -0.5])
    with pytest.raises(ValueError, match="Stereoquelle"):
        process_audio(source[:, :1], 8000, DSPSettings(phase_cancel_enabled=True))


def test_spectral_mask_and_noise_reduction_keep_finite_audio():
    sample_rate = 8000
    rng = np.random.default_rng(42)
    time_axis = np.arange(sample_rate, dtype=np.float32) / sample_rate
    source = (0.3 * np.sin(2 * np.pi * 300 * time_axis) + 0.03 * rng.standard_normal(len(time_axis)))[:, None]

    result = process_audio(
        source,
        sample_rate,
        DSPSettings(
            spectral_mask_enabled=True,
            noise_reduction_enabled=True,
            noise_strength=0.8,
        ),
    )["Processed (DSP)"]

    assert result.shape == source.shape
    assert np.isfinite(result).all()
    assert not np.allclose(result, source)


def test_invalid_filter_band_is_rejected():
    source = np.zeros((100, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="Hochpass muss unterhalb"):
        process_audio(
            source,
            8000,
            DSPSettings(frequency_filter_enabled=True, low_cut_hz=800, high_cut_hz=500),
        )


def test_saved_stem_processing_writes_a_new_reopenable_result(tmp_path):
    sample_rate = 8000
    time_axis = np.arange(sample_rate, dtype=np.float32) / sample_rate
    original = (0.25 * np.sin(2 * np.pi * 440 * time_axis))[:, None]
    source_path = tmp_path / "source.wav"
    sf.write(source_path, original, sample_rate)
    parent_folder = tmp_path / "runs" / "parent"
    parent_folder.mkdir(parents=True)
    input_stem = parent_folder / "instrumental.wav"
    sf.write(input_stem, original, sample_rate, subtype="FLOAT")
    parent_result = SavedSeparation(
        folder=parent_folder,
        stem_paths={"Instrumental": input_stem},
        metadata_path=parent_folder / "separation.json",
        processing_seconds=1.0,
        model_name="Fixture model",
        model_version="test",
        backend="CPU test",
        source_path=source_path,
    )

    result = process_saved_stem(
        input_stem,
        "Instrumental",
        parent_result,
        tmp_path / "runs",
        DSPSettings(hpss_enabled=True),
    )

    assert set(result.stem_paths) == {"Harmonic", "Percussive"}
    assert all(path.is_file() for path in result.stem_paths.values())
    metadata = result.metadata_path.read_text(encoding="utf-8")
    assert '"workflow": "dsp_postprocessing"' in metadata
    assert [saved.folder for saved in load_saved_separations(tmp_path / "runs")] == [result.folder]

