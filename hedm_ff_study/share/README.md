# `ge5io.py` — reading and writing GE detector `.ge5` files

Standalone. Needs only **NumPy**. Drop the single file anywhere and import it.

```bash
python ge5io.py scan.ge5 --dark scan.dark      # print geometry + statistics
```

---

## The file format

```
[ header: 8192 bytes ][ frame 0 ][ frame 1 ] … [ frame N-1 ]
```

Each frame is `ny × nx` **uint16**, little-endian, C-order, no separators — so
the file is a 3-D array of shape `(nframes, ny, nx)`. For the GE detectors
`ny = nx = 2048`.

### Do not trust `EDF_HeaderSize`

The ASCII header looks like this:

```
{EDF_DataBlockID = 1.Image.Psd ;
 EDF_HeaderSize = 8130 ;
 ByteOrder = LowByteFirst ;
 Num_Images = 1441 ;
 DataType = UnsignedShort ; }
```

It says **8130**, but the block on disk is padded to **8192**. Use
`detect_header()`, which picks the size satisfying

```
(filesize − header) % (ny · nx · 2) == 0
```

For our 12,087,992,320-byte file only 8192 works:

| header | frames | remainder |
|---:|---:|---:|
| 0 | 1441 | 8192 |
| **8192** | **1441** | **0** ✅ |
| 16384 | 1440 | 8,380,416 |

This doubles as a corruption check. It caught a dark file that had silently
stopped at 51 % of its transfer — no header size divided it evenly.

### The third dimension is **omega**, not space

One frame per sample-rotation step. A Bragg peak from one grain appears over a
handful of *consecutive* omega frames as the crystal rotates through its
diffraction condition. Treat the axis as angular, not spatial.

**The angular step is not in the file.** It comes from the MIDAS parameter file
(`OmegaStep`). For a 1441-frame scan, 1440 × 0.25° = 360° fits exactly, but
that is inference, not metadata.

---

## Dark frames

Raw frames sit on a large detector pedestal. Measured on
`park_ss_ff_270MPa_000510`:

| | mean | σ |
|---|---:|---:|
| raw | 1889.5 | 75.8 |
| after dark subtraction | **0.5** | **4.9** |

The dark is a short series (10 frames here) taken with the beam off. Averaging
it and subtracting per-pixel removes the pedestal **and** the fixed-pattern
component — σ drops 75 → 5, a 15× reduction in the noise a compressor has to
encode. What remains is shot noise plus real peaks (up to ~2000 counts above
background).

Two practical points:

- **Frame 0 is usually an outlier** (mean 1852 vs 1890 for the rest), in both
  data and dark. `read_dark()` skips it by default (`skip_first=1`).
- **Dead/hot pixels cancel.** We see 8 pixels stuck at 1300 and 16 at 16349,
  identical in data and dark, so subtraction removes them. Do not mistake them
  for signal: they make `min`/`max` identical across every frame.

---

## API

```python
import ge5io

ge5io.inspect(path)                     # dict: header, nframes, size, statistics
ge5io.detect_header(path)               # (header_bytes, nframes), verified
ge5io.open_ge5(path)                    # (np.memmap uint16 (n,ny,nx), n)
ge5io.read_dark(path, skip_first=1)     # mean dark frame, float32 (ny,nx)
ge5io.iter_chunks(path, nframes=64, dark=dark)   # yields (first_index, float32 chunk)
ge5io.write_ge5(out, frames, template=path, dark=dark)   # drop-in .ge5
ge5io.read_header_bytes(path)           # raw header, to copy verbatim
```

### Reading

`open_ge5` returns a **memory map** — nothing is read until you slice it, so
opening a 12 GB file is free. I/O happens when you materialise a chunk:

```python
dark = ge5io.read_dark('scan.dark')
for first, chunk in ge5io.iter_chunks('scan.ge5', nframes=64, dark=dark):
    ...   # chunk is float32 (64, 2048, 2048) == 1 GiB
```

**Chunking is required, not an optimisation.** A 1441-frame scan is 11.3 GiB as
uint16 but **22.5 GiB as float32**, before working copies. 64 frames gives 1 GiB
chunks, which measured fastest per GiB in our tests (20–25 s/GiB, flat from 16
to 180 frames).

Chunk boundaries cut across omega, so a peak straddling one is split between two
chunks. At 64 frames that is a rare edge effect — but if it matters for your
analysis, overlap the chunks.

### Writing back

For the round-trip `read → process → write → feed to MIDAS unchanged`:

```python
ge5io.write_ge5('out.ge5', frames, template='scan.ge5', dark=dark)
```

- copies the original header **verbatim**, so downstream readers see an
  identical format
- rounds float → nearest uint16
- `dark=` adds the dark frame back, if you subtracted it
- **`clip=True` (default) clamps to [0, 65535]** — keep it on. A lossy
  round-trip can push background pixels slightly negative, and without clipping
  −50 wraps to **65486**, i.e. a fake saturated pixel in the middle of your
  background.

Verified: read → dark-subtract → `write_ge5` → reread is **bit-identical** to
the original, and the header matches byte-for-byte.

---

## Scale

One layer, `park_ss_ff_270MPa_000510.edf.ge5`:

| | |
|---|---|
| file | 12.09 GB (11.26 GiB) |
| geometry | 1441 × 2048 × 2048 uint16 |
| voxels | 6.04 billion |
| as float32 | 22.52 GiB |
| 64-frame chunk | 512 MiB → **1024 MiB** float32, 22.5 chunks/scan |
| dark | 80 MiB, 10 frames |

---

## Gotchas, condensed

1. `EDF_HeaderSize` under-reports (8130 vs 8192) — verify by divisibility.
2. The failed divisibility check is your truncation detector.
3. Frame 0 is an outlier in both data and dark.
4. Dead/hot pixels are constant in both; they cancel on subtraction.
5. float32 doubles the footprint — chunk.
6. Clip before casting back to uint16, or negatives wrap to ~65535.
7. The third axis is rotation; its step size lives in the MIDAS parameter file.
