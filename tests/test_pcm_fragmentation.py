import pytest

from livekit.agents.utils.audio import AudioByteStream

from .pcm_fragmentation import fragment_pcm

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("seed", [0, 1, 42, 31337])
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("progressive", [False, True])
def test_fragmentation_preserves_complete_pcm(
    seed: int, channels: int, progressive: bool
) -> None:
    pcm = bytes(range(256)) * 16
    schedule = fragment_pcm(
        pcm, sample_rate=16000, channels=channels, seed=seed, max_chunk=97
    )
    assert schedule == fragment_pcm(
        pcm, sample_rate=16000, channels=channels, seed=seed, max_chunk=97
    )
    stream = AudioByteStream(16000, channels, 160, progressive)
    emitted = bytearray()
    for fragment in schedule:
        frames = stream.push(pcm[fragment.offset : fragment.offset + fragment.size])
        if fragment.flush:
            frames.extend(stream.flush())
        emitted.extend(b"".join(frame.data.tobytes() for frame in frames))
        assert emitted == pcm[: len(emitted)], (seed, fragment)
        if fragment.flush:
            assert len(emitted) == fragment.complete_bytes, (seed, fragment)
    assert emitted == pcm


def test_incomplete_stereo_tail_stays_buffered() -> None:
    pcm = b"abcdefghijk"
    stream = AudioByteStream(16000, 2, 2)
    output = bytearray()
    for part in fragment_pcm(pcm, sample_rate=16000, channels=2, seed=42, max_chunk=3):
        frames = stream.push(pcm[part.offset : part.offset + part.size])
        if part.flush:
            frames.extend(stream.flush())
        output.extend(b"".join(frame.data.tobytes() for frame in frames))
    assert output == pcm[:8]
    frames = stream.push(b"l") + stream.flush()
    assert b"".join(frame.data.tobytes() for frame in frames) == b"ijkl"


@pytest.mark.parametrize("sample_rate,channels,max_chunk", [(0, 1, 1), (1, 0, 1), (1, 1, 0)])
def test_invalid_fixture_arguments(sample_rate: int, channels: int, max_chunk: int) -> None:
    with pytest.raises(ValueError):
        fragment_pcm(b"", sample_rate=sample_rate, channels=channels, seed=0, max_chunk=max_chunk)
