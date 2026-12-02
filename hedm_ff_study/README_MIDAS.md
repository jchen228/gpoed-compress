# MIDAS validation — handoff

**Goal:** decide whether lossy compression of FF-HEDM detector frames preserves
the *science* — i.e. whether MIDAS recovers the same grains from decompressed
frames as from the originals.

**Status: not started. Blocked on one file.** Everything else is in place.

---

## 1. What is blocking this

### The 270 MPa MIDAS parameter file (`.txt`)

Without it there is no detector geometry, no `RingThresh`, no `OmegaStep`, no
`Dark` path — so MIDAS cannot run at all. This has been the blocker for weeks.

Ask **Hemant or Dishant** for:

| item | why |
|---|---|
| the parameter `.txt` for **270 MPa, layer 000510** | everything depends on it |
| which **quality metric** counts | grain count? misorientation? centroid? strain? decides the headline number |
| the **omega step** | 1440 × 0.25° = 360° fits exactly, but that is inference, not metadata |

Note the README in this repo mentions `ps_ss_290.txt`, but our data is
**270 MPa, layer 000510** — so that is probably the wrong file.

### What we already have

```
data/park_ss_ff_270MPa_000510.edf.ge5     12.09 GB, 1441 x 2048 x 2048 uint16
data/park_ss_ff_270MPa_000510.edf.dark    80 MB, 10 frames  (verified)
src/MIDAS/                                 BUILT, 30 binaries in FF_HEDM/bin
```

---

## 2. Why this matters — the question is sharper than "does it work"

We measured peak survival using MIDAS's own `RingThresh = 10` on a real chunk.
This is a *proxy* (threshold + connected components, not MIDAS's peak fitter),
but it is quantitative:

| eb (counts) | peaks lost | spurious peaks | intensity error |
|---:|---:|---:|---:|
| 0.5 | 0.8 % | 1.2 % | 2 % |
| 2 | 3.2 % | 4.3 % | 7 % |
| **8** | **10.5 %** | **26.1 %** | 16 % |
| **16** | **23.8 %** | **58.6 %** | 29 % |
| **32** | **39.4 %** | 22.7 % | 61 % |

**The compression method only beats plain QoZ at eb >= 4**, and at those bounds
the peak damage is large. At eb <= 2, where damage looks acceptable, the hybrid
and plain QoZ are *indistinguishable*.

So the MIDAS run is not a formality — it decides whether there is a result at
all:

* **If MIDAS tolerates eb = 8** → ~1200x compression with no science loss. Strong
  result.
* **If MIDAS breaks above eb = 2** → the usable regime is exactly where the
  method adds nothing. Clean negative result.

Both are publishable. Not knowing is what is not.

See `paper_figs/fig10_peak_visual.pdf` — at eb = 8 the background develops
false structure; at eb = 32 peaks become visibly blocky and peak *flanks* (which
determine centroid and integrated intensity) distort badly.

---

## 3. The procedure, once the parameter file arrives

### Step 1 — baseline reconstruction on ORIGINAL frames

```bash
cp <param>.txt ps_270_orig.txt
# edit: Dark, RawFolder, FileStem=park_ss_ff_270MPa, Ext=.ge5,
#       StartFileNrFirstLayer=510
python src/MIDAS/FF_HEDM/workflows/ff_MIDAS.py \
    -resultFolder results/midas/orig -paramFN ps_270_orig.txt -nCPUs 32
```
Keep `results/midas/orig/LayerNr_1/Grains.csv` — this is the reference.

For raw GE files drive with `-paramFN`; `-dataFN` is for HDF5 / `.MIDAS.zip`.

### Step 2 — produce decompressed GE5 files

**The whole 1441-frame scan is needed, not one chunk.** It is 22.5 chunks of 64
frames, reassembled into one file with the original header and **the same
filename**.

```python
import ge5io, numpy as np   # share/ge5io.py — standalone, NumPy only

dark = ge5io.read_dark('data/park_ss_ff_270MPa_000510.edf.dark')
out  = []
for first, chunk in ge5io.iter_chunks(GE5, nframes=64, dark=dark):
    rec = compress_then_decompress(chunk, eb)      # plain or hybrid
    out.append(rec)
ge5io.write_ge5(f'decomp/{method}_eb{eb}/park_ss_ff_270MPa_000510.edf.ge5',
                np.concatenate(out), template=GE5, dark=dark)
```

`write_ge5` copies the original header verbatim, adds the dark back, rounds to
uint16 and **clips to [0, 65535]**. Keep the clip on: a lossy round trip pushes
background pixels slightly negative and without clipping −50 wraps to 65486,
planting a fake saturated pixel. Verified: read → dark-subtract → write → reread
is bit-identical.

### Step 3 — re-run MIDAS per configuration

Copy the parameter file, point `RawFolder` at `decomp/<method>_eb<N>/`, run into
`results/midas/<method>_eb<N>/`.

Suggested grid: eb ∈ {0.5, 1, 2, 4, 8} × {plain, hybrid}. Start at **eb = 2 and
eb = 8** — they bracket the interesting boundary.

### Step 4 — compare grains

MIDAS ships the matcher; do not write one.

```bash
midas-match-grains match <orig>/Grains.csv <decomp>/Grains.csv
```

**Do not use `utils/match_grains.py`** — it is a deprecated shim whose own
docstring records that it hardcoded column positions and silently filtered on
`RMSErrorStrain` instead of radius. Use the `midas_process_grains` package.

Report per configuration: grains indexed, matched/lost/spurious, misorientation,
centroid position error (µm), strain difference (µε).

---

## 4. Intermediate option — cheaper than full indexing

MIDAS built `PeaksFittingOMPZarrRefactor`, its real peak finder (2-D profile
fitting, sub-pixel centroids, integrated intensity, ω-merging). Running *that*
on original vs decompressed frames gives MIDAS-grade peak metrics in minutes
rather than hours, without full indexing.

It is Zarr-based and ring-aware, so it still needs the parameter file — but it
is the fastest first answer once the file exists.

---

## 5. Things that will bite you

1. **`EDF_HeaderSize` lies** — reports 8130, the block is padded to **8192**.
   `ge5io.detect_header()` verifies by divisibility. This also caught a dark
   file that had silently truncated at 51 % of its transfer.
2. **Frame 0 is an outlier** in both data and dark (mean 1852 vs 1890).
   `read_dark()` skips it by default.
3. **Dead/hot pixels**: 8 stuck at 1300, 16 at 16349, identical in data and
   dark, so subtraction removes them. They make min/max identical on every
   frame — not a bug.
4. **float32 doubles the footprint** — 11.3 GiB on disk, 22.5 GiB in memory.
   Chunk; 64 frames measured fastest.
5. **`export OMP_NUM_THREADS=1`** before anything touching the GP. Unpinned on a
   many-core node it is **>780 s vs 19.6 s** — a 40x penalty.
6. **Slurm QOS requires `--gres=gpu:1`** on this partition. A job without it
   sits `PENDING (QOSMinGRES)` forever with no error.
7. **Sparse/constant slices break the GP.** An all-zero slice collapses the
   hyperparameter fit to NaN. Our `run_slicewise.py` now detects constant slices
   and gates on >50 % near-minimum. HEDM frames with no Bragg peaks will hit
   this.

---

## 6. Files you need

| path | what |
|---|---|
| `share/ge5io.py` | standalone GE5 reader/writer, NumPy only. `share/README.md` explains the format |
| `scripts/run_ge5.py` | compression sweep over a GE5 chunk |
| `scripts/peak_metrics.py` | peak-restricted quality (the proxy metric) |
| `scripts/run_peakqual.py` | peak-quality sweep driver |
| `rate_distortion.csv` | 196 rows: rate, CR, PSNR, NRMSE, MSE for every run so far |
| `paper_figs/` | 14 figures, vector PDF |
| `ROBERT_ACTIONS.md` | status of every action item |

Everything is on branch `feat/hedm-ff-jax-study` of
`github.com/jchen228/gpoed-compress`, under `hedm_ff_study/`.
