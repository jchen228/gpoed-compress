#!/usr/bin/env python3
"""
ge5io.py -- read / write GE detector .ge5 files (APS far-field HEDM).

Self-contained: needs only NumPy. No project dependencies.

FILE FORMAT
-----------
A .ge5 is a fixed-size header followed by raw uint16 frames, little-endian,
C-order, with no per-frame separators:

    [ header: 8192 bytes ][ frame 0 ][ frame 1 ] ... [ frame N-1 ]

Each frame is ny x nx uint16 (2048 x 2048 for the GE detectors), so the file
is a 3-D volume of shape (nframes, ny, nx).

The header is an EDF-style ASCII block, e.g.

    {EDF_DataBlockID = 1.Image.Psd ;
     EDF_HeaderSize = 8130 ;
     ByteOrder = LowByteFirst ;
     Num_Images = 1441 ;
     DataType = UnsignedShort ; }

Note EDF_HeaderSize says 8130 but the block is PADDED TO 8192. Always verify
rather than trust it -- `detect_header()` below picks the header size that
makes the remaining bytes an exact multiple of the frame size.

THE THIRD DIMENSION IS OMEGA (sample rotation angle), not a spatial axis.
One frame per rotation step. A peak from one grain appears over a handful of
consecutive omega frames as the crystal rotates through its diffraction
condition. The angular step is NOT in the header -- it comes from the MIDAS
parameter file (OmegaStep).

DARK FRAMES
-----------
Raw frames sit on a large detector pedestal (~1890 counts, sigma ~75 on the
data we have). A dark file -- same format, typically ~10 frames -- is averaged
and subtracted per pixel. After subtraction the background is ~0 with
sigma ~5, i.e. the fixed-pattern component is removed and only shot noise and
real Bragg peaks remain. Frame 0 of both data and dark is often anomalous
(mean 1852 vs 1890 in our file), so `read_dark()` skips it by default.

Dead/hot pixels appear as constant values in BOTH data and dark (we see 8
pixels stuck at 1300 and 16 at 16349), so subtraction removes them too.

USAGE
-----
    import ge5io

    info = ge5io.inspect('scan.ge5')            # header size, nframes, stats
    dark = ge5io.read_dark('scan.dark')         # mean dark frame, float32

    # memory-map; never loads 12 GB at once
    vol, n = ge5io.open_ge5('scan.ge5')

    for first, chunk in ge5io.iter_chunks('scan.ge5', nframes=64, dark=dark):
        ...                                     # chunk is float32 (nf, ny, nx)

    # after lossy round-trip, write a drop-in replacement file
    ge5io.write_ge5('out.ge5', frames, template='scan.ge5')

CLI
---
    python ge5io.py scan.ge5                    # print geometry + statistics
    python ge5io.py scan.ge5 --dark scan.dark   # include dark-subtracted stats
"""
from __future__ import annotations

import os
from typing import Iterator, Optional, Tuple

import numpy as np

__all__ = ['detect_header', 'inspect', 'open_ge5', 'read_dark',
           'iter_chunks', 'write_ge5', 'read_header_bytes']

DEFAULT_HEADER = 8192
DEFAULT_NY = 2048
DEFAULT_NX = 2048
DTYPE = np.uint16


# ──────────────────────────────────────────────────────────────────────────
# geometry
# ──────────────────────────────────────────────────────────────────────────

def detect_header(path: str, ny: int = DEFAULT_NY, nx: int = DEFAULT_NX,
                  candidates=(8192, 8130, 0, 16384)) -> Tuple[int, int]:
    """Return (header_bytes, nframes), choosing the header that divides exactly.

    Do not trust EDF_HeaderSize: it reports the ASCII length (8130) while the
    block on disk is padded (8192). Only one candidate normally satisfies
        (filesize - header) % (ny*nx*2) == 0
    and that is the right one.
    """
    size = os.path.getsize(path)
    frame = ny * nx * 2
    exact = [(h, (size - h) // frame) for h in candidates
             if size > h and (size - h) % frame == 0]
    if not exact:
        raise ValueError(
            f'{path}: no candidate header in {candidates} divides evenly '
            f'(size={size}, frame={frame}). Either ny/nx are wrong or the '
            f'file is truncated — size/frame = {(size - 8192)/frame:.3f}.')
    if len(exact) > 1:
        # prefer the conventional 8192 when several fit (can happen for
        # very small files)
        for h, n in exact:
            if h == DEFAULT_HEADER:
                return h, n
    return exact[0]


def read_header_bytes(path: str, header: Optional[int] = None) -> bytes:
    """Raw header block, for copying verbatim into a derived file."""
    if header is None:
        header, _ = detect_header(path)
    with open(path, 'rb') as f:
        return f.read(header)


def open_ge5(path: str, header: Optional[int] = None, ny: int = DEFAULT_NY,
             nx: int = DEFAULT_NX) -> Tuple[np.memmap, int]:
    """Memory-map a .ge5 as (nframes, ny, nx) uint16. Does not read the data."""
    if header is None:
        header, n = detect_header(path, ny, nx)
    else:
        n = (os.path.getsize(path) - header) // (ny * nx * 2)
    mm = np.memmap(path, dtype=DTYPE, mode='r', offset=header, shape=(n, ny, nx))
    return mm, n


# ──────────────────────────────────────────────────────────────────────────
# dark
# ──────────────────────────────────────────────────────────────────────────

def read_dark(path: str, skip_first: int = 1, header: Optional[int] = None,
              ny: int = DEFAULT_NY, nx: int = DEFAULT_NX) -> np.ndarray:
    """Mean dark frame as float32 (ny, nx).

    skip_first=1 drops frame 0, which is routinely an outlier (we measure mean
    1852 vs 1890 for the rest). Set 0 to use every frame.
    """
    mm, n = open_ge5(path, header, ny, nx)
    if skip_first >= n:
        raise ValueError(f'skip_first={skip_first} but dark has only {n} frames')
    return np.asarray(mm[skip_first:], dtype=np.float32).mean(axis=0)


# ──────────────────────────────────────────────────────────────────────────
# chunked reading
# ──────────────────────────────────────────────────────────────────────────

def iter_chunks(path: str, nframes: int = 64, dark: Optional[np.ndarray] = None,
                first_frame: int = 0, max_chunks: int = 0,
                header: Optional[int] = None, ny: int = DEFAULT_NY,
                nx: int = DEFAULT_NX) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield (first_frame_index, chunk) with chunk float32 (nf, ny, nx).

    Chunking is REQUIRED, not an optimisation: a 1441-frame scan is 11.3 GiB as
    uint16 but 22.5 GiB as float32, before any working copies. 64 frames gives
    1 GiB chunks, which measured fastest per GiB in our tests.

    Chunk boundaries cut across omega, so a Bragg peak spanning a boundary is
    split between two chunks. At 64 frames that is a rare edge effect, but it
    is real — consider overlapping chunks if it matters for your analysis.
    """
    mm, n_total = open_ge5(path, header, ny, nx)
    starts = range(first_frame, n_total - nframes + 1, nframes)
    for i, s in enumerate(starts):
        if max_chunks and i >= max_chunks:
            break
        a = np.ascontiguousarray(mm[s:s + nframes], dtype=np.float32)
        if dark is not None:
            a -= dark
        yield s, a


# ──────────────────────────────────────────────────────────────────────────
# writing
# ──────────────────────────────────────────────────────────────────────────

def write_ge5(path: str, frames: np.ndarray, template: Optional[str] = None,
              header_bytes: Optional[bytes] = None, dark: Optional[np.ndarray] = None,
              clip: bool = True) -> None:
    """Write frames back out as a drop-in .ge5.

    Intended for the round-trip
        read -> (de)compress -> write -> feed the result to MIDAS unchanged.

    frames : (nf, ny, nx) float or uint16. Floats are rounded to nearest.
    template / header_bytes : copy the original header verbatim so downstream
        readers see an identical format. Supply exactly one.
    dark : if the frames were dark-subtracted, pass the same dark frame to add
        it back before writing, so the file is comparable to the original.
    clip : clamp to [0, 65535] before casting. Leave on — lossy round-trips can
        push background pixels slightly negative, which would otherwise wrap
        around to ~65535 and create fake bright pixels.
    """
    if (template is None) == (header_bytes is None):
        raise ValueError('supply exactly one of template= or header_bytes=')
    if header_bytes is None:
        header_bytes = read_header_bytes(template)

    a = np.asarray(frames)
    if dark is not None:
        a = a + dark
    if a.dtype != DTYPE:
        a = np.rint(a)
        if clip:
            a = np.clip(a, 0, 65535)
        elif a.min() < 0 or a.max() > 65535:
            raise ValueError('values outside uint16 range and clip=False')
        a = a.astype(DTYPE)

    with open(path, 'wb') as f:
        f.write(header_bytes)
        a.tofile(f)


# ──────────────────────────────────────────────────────────────────────────
# inspection
# ──────────────────────────────────────────────────────────────────────────

def inspect(path: str, ny: int = DEFAULT_NY, nx: int = DEFAULT_NX,
            sample_stride: int = 40) -> dict:
    """Geometry plus statistics from a strided sample of frames."""
    header, n = detect_header(path, ny, nx)
    mm, _ = open_ge5(path, header, ny, nx)
    s = np.asarray(mm[::sample_stride], dtype=np.float32)
    return dict(
        path=path, bytes=os.path.getsize(path), header=header, nframes=n,
        ny=ny, nx=nx, dtype='uint16',
        gib_uint16=os.path.getsize(path) / 2 ** 30,
        gib_float32=n * ny * nx * 4 / 2 ** 30,
        sampled_frames=s.shape[0],
        min=float(s.min()), max=float(s.max()),
        mean=float(s.mean()), std=float(s.std()),
        pct=[float(np.percentile(s, q)) for q in (50, 90, 99, 99.9)],
    )


def _main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('ge5')
    ap.add_argument('--dark', default=None)
    ap.add_argument('--ny', type=int, default=DEFAULT_NY)
    ap.add_argument('--nx', type=int, default=DEFAULT_NX)
    a = ap.parse_args()

    i = inspect(a.ge5, a.ny, a.nx)
    print(f"{i['path']}")
    print(f"  {i['bytes']:,} bytes   header={i['header']}   "
          f"{i['nframes']} frames of {i['ny']}x{i['nx']} uint16")
    print(f"  {i['gib_uint16']:.2f} GiB on disk -> "
          f"{i['gib_float32']:.2f} GiB as float32")
    print(f"  sampled {i['sampled_frames']} frames: "
          f"min={i['min']:.0f} max={i['max']:.0f} "
          f"mean={i['mean']:.2f} std={i['std']:.2f}")
    print(f"  percentiles 50/90/99/99.9: "
          f"{'/'.join(f'{v:.0f}' for v in i['pct'])}")

    if a.dark:
        d = read_dark(a.dark, ny=a.ny, nx=a.nx)
        print(f"\ndark {a.dark}: mean={d.mean():.2f} std={d.std():.2f}")
        mm, n = open_ge5(a.ge5, i['header'], a.ny, a.nx)
        mid = np.asarray(mm[n // 2], dtype=np.float32) - d
        print(f"  frame {n//2} after subtraction: mean={mid.mean():.2f} "
              f"std={mid.std():.2f} max={mid.max():.0f}  "
              f"pixels>500cts={(mid > 500).sum()}")
    return 0


if __name__ == '__main__':
    raise SystemExit(_main())
