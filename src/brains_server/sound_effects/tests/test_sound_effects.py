from brains_server.sound_effects import Sound, get_sound_frames


def test_get_sound_frames() -> None:
    """Test loading sound effect frames."""
    for sound in Sound:
        frames = get_sound_frames(sound)
        assert len(frames) > 0
        for frame in frames:
            assert frame.dtype == "int16"
            assert frame.ndim == 1
            assert frame.size == 480  # 10ms of audio at 48kHz
