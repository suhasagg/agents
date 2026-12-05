"""Deterministic byte fragmentation for provider-independent PCM tests."""

from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Fragment:
    offset: int
    size: int
    flush: bool
    complete_bytes: int


def fragment_pcm(
    pcm: bytes,
    *,
    sample_rate: int,
    channels: int,
    seed: int,
    max_chunk: int = 4096,
    allow_empty: bool = True,
) -> tuple[Fragment, ...]:
    """Produce a replayable schedule with complete-frame byte checkpoints.

    Offsets are byte offsets into pcm. A flush checkpoint is cumulative;
    trailing incomplete interleaved samples must stay buffered.
    """
    if sample_rate <= 0 or channels <= 0 or max_chunk <= 0:
        raise ValueError("sample_rate, channels and max_chunk must be positive")
    stride = channels * 2
    rng = Random(seed)
    result: list[Fragment] = []
    offset = 0
    while offset < len(pcm):
        if allow_empty and rng.randrange(5) == 0:
            result.append(Fragment(offset, 0, False, offset - offset % stride))
        size = min(rng.randint(1, max_chunk), len(pcm) - offset)
        end = offset + size
        result.append(Fragment(offset, size, rng.randrange(3) == 0, end - end % stride))
        offset = end
    result.append(Fragment(offset, 0, True, offset - offset % stride))
    return tuple(result)
