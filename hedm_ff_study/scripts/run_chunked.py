#!/usr/bin/env python3
"""
Chunked processing of a full GE5 scan, with per-phase timing.

Processes all frames in fixed-size chunks (the way a production run must,
since the full 12 GB scan does not fit comfortably in memory as float32),
and records compression AND decompression timings per chunk, split into
GP / QoZ / IO phases.

Two modes:
  --overlap none    strictly sequential (baseline)
  --overlap io      prefetch the next chunk from disk on a background thread
                    while the current one is being compressed

Robert's note was to overlap computation and communication; disk read is
the "communication" here. Whether it helps depends on the read being a
meaningful fraction of the chunk time -- which this measures.
"""
import argparse
import json
import os
import queue
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import smoke_hybrid as sh  # pins BLAS threads before numpy

import numpy as np
from run_ge5 import open_ge5


def reader_thread(mm, starts, nframes, dark, q, stop):
    """Prefetch chunks from disk (and dark-subtract) ahead of the compressor."""
    for s in starts:
        if stop.is_set():
            break
        t0 = time.time()
        a = np.ascontiguousarray(mm[s:s + nframes], dtype=np.float32)
        if dark is not None:
            a -= dark
        q.put((s, a, time.time() - t0))
    q.put(None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ge5')
    ap.add_argument('--dark', default=None)
    ap.add_argument('--dark-skip-first', type=int, default=1)
    ap.add_argument('--header', type=int, default=8192)
    ap.add_argument('--ny', type=int, default=2048)
    ap.add_argument('--nx', type=int, default=2048)
    ap.add_argument('--nframes', type=int, default=64, help='frames per chunk')
    ap.add_argument('--first-frame', type=int, default=0,
                    help='frame index to start chunking from')
    ap.add_argument('--max-chunks', type=int, default=0, help='0 = all')
    ap.add_argument('--eb', type=float, default=8.0, help='absolute bound, counts')
    ap.add_argument('--anchor-frac', type=float, default=0.10)
    ap.add_argument('--max-step', type=int, default=0)
    ap.add_argument('--gp-levels', type=int, default=2)
    ap.add_argument('--methods', nargs='+', default=['plain', 'hybrid'])
    ap.add_argument('--overlap', choices=['none', 'io'], default='none')
    ap.add_argument('--workers', type=int, default=1,
                    help='process N chunks concurrently. The real overlap '
                         'opportunity: while chunk N is inside the QoZ '
                         'subprocess (external CPU process, GIL released), '
                         'chunk N+1 can run its GP pre-pass on the GPU.')
    ap.add_argument('--json', default=None)
    a = ap.parse_args()

    mm, n_total = open_ge5(a.ge5, a.header, a.ny, a.nx)
    dark = None
    if a.dark:
        dmm, _ = open_ge5(a.dark, a.header, a.ny, a.nx)
        dark = np.asarray(dmm[a.dark_skip_first:], dtype=np.float32).mean(axis=0)

    starts = list(range(a.first_frame, n_total - a.nframes + 1, a.nframes))
    if a.max_chunks:
        starts = starts[:a.max_chunks]
    mib = a.nframes * a.ny * a.nx * 4 / 2 ** 20
    print(f'{Path(a.ge5).name}: {n_total} frames -> {len(starts)} chunks of '
          f'{a.nframes} ({mib:.0f} MiB each)  eb={a.eb} counts  '
          f'overlap={a.overlap}  dark={"yes" if dark is not None else "no"}',
          flush=True)

    rows = []
    t_wall0 = time.time()
    t_read_total = 0.0

    q = queue.Queue(maxsize=2)
    stop = threading.Event()
    if a.overlap == 'io':
        th = threading.Thread(target=reader_thread,
                              args=(mm, starts, a.nframes, dark, q, stop),
                              daemon=True)
        th.start()

    if a.workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        import threading as _th
        lock = _th.Lock()

        def do_chunk(i_s):
            i, s = i_s
            t0 = time.time()
            d = np.ascontiguousarray(mm[s:s + a.nframes], dtype=np.float32)
            if dark is not None:
                d -= dark
            t_read = time.time() - t0
            dr = float(d.max() - d.min())
            eb_rel = a.eb / dr
            local = []
            with tempfile.TemporaryDirectory() as td:
                for meth in a.methods:
                    if meth == 'plain':
                        m = sh.run_plain(d, a.eb, td)
                    else:
                        m = sh.run_hybrid(d, eb_rel, td, a.anchor_frac,
                                          a.max_step, a.gp_levels)
                    m.update(method=meth, chunk=i, start=s,
                             nframes=a.nframes, eb_abs_requested=a.eb,
                             read_time=t_read, overlap=f'workers{a.workers}',
                             mib=mib)
                    local.append(m)
            with lock:
                for m in local:
                    if 'error' not in m:
                        print(f'  chunk {i:>3} {m["method"]:7s} '
                              f'CR={m["cr"]:8.2f}x  tc={m["comp_time"]:6.2f}s  '
                              f'td={m["decomp_time"]:6.2f}s', flush=True)
            return local, t_read

        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for local, tr in ex.map(do_chunk, list(enumerate(starts))):
                rows.extend(local)
                t_read_total += tr
        stop.set()
        wall = time.time() - t_wall0
        ok = [r for r in rows if 'error' not in r]
        print(f'\n=== {len(ok)}/{len(rows)} runs ok; bound respected '
              f'{sum(r["bound_ok"] for r in ok)}/{len(ok)} ===')
        print(f'wall={wall:.1f}s  workers={a.workers}')
        for meth in a.methods:
            sel = [r for r in ok if r['method'] == meth]
            if not sel:
                continue
            gib = len(sel) * mib / 1024
            tc = sum(r['comp_time'] for r in sel)
            td = sum(r['decomp_time'] for r in sel)
            print(f'  {meth:7s} sum-of-parts {tc+td:7.1f}s  '
                  f'(wall-limited throughput {gib*1024/wall:.0f} MiB/s)')
        if a.json:
            Path(a.json).write_text(json.dumps(rows, indent=2))
            print(f'wrote {a.json}')
        return 0 if ok and all(r['bound_ok'] for r in ok) else 1

    with tempfile.TemporaryDirectory() as tmpd:
        for i, s in enumerate(starts):
            if a.overlap == 'io':
                item = q.get()
                if item is None:
                    break
                s, data, t_read = item
            else:
                t0 = time.time()
                data = np.ascontiguousarray(mm[s:s + a.nframes], dtype=np.float32)
                if dark is not None:
                    data -= dark
                t_read = time.time() - t0
            t_read_total += t_read

            dr = float(data.max() - data.min())
            eb_rel = a.eb / dr
            for meth in a.methods:
                if meth == 'plain':
                    m = sh.run_plain(data, a.eb, tmpd)
                else:
                    m = sh.run_hybrid(data, eb_rel, tmpd, a.anchor_frac,
                                      a.max_step, a.gp_levels)
                m.update(method=meth, chunk=i, start=s, nframes=a.nframes,
                         eb_abs_requested=a.eb, read_time=t_read,
                         overlap=a.overlap, mib=mib)
                rows.append(m)
                if 'error' in m:
                    print(f'  chunk {i:>3} {meth:7s} ERROR: {m["error"]}', flush=True)
                else:
                    print(f'  chunk {i:>3} [{s:>5}:{s+a.nframes:>5}] {meth:7s} '
                          f'CR={m["cr"]:8.2f}x  read={t_read:5.2f}s  '
                          f'tc={m["comp_time"]:6.2f}s  td={m["decomp_time"]:6.2f}s  '
                          f'bound={m["bound_ok"]}', flush=True)
            del data
    stop.set()

    wall = time.time() - t_wall0
    ok = [r for r in rows if 'error' not in r]
    print(f'\n=== {len(ok)}/{len(rows)} runs ok; bound respected '
          f'{sum(r["bound_ok"] for r in ok)}/{len(ok)} ===')
    print(f'wall={wall:.1f}s  total read={t_read_total:.1f}s '
          f'({100*t_read_total/wall:.1f}% of wall)')
    for meth in a.methods:
        sel = [r for r in ok if r['method'] == meth]
        if not sel:
            continue
        tc = sum(r['comp_time'] for r in sel)
        td = sum(r['decomp_time'] for r in sel)
        gib = len(sel) * mib / 1024
        print(f'  {meth:7s} compress {tc:7.1f}s  decompress {td:7.1f}s  '
              f'total {tc+td:7.1f}s  ({(tc+td)/gib:.1f} s/GiB, '
              f'{gib*1024/(tc+td):.0f} MiB/s)')
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=2))
        print(f'wrote {a.json}')
    return 0 if ok and all(r['bound_ok'] for r in ok) else 1


if __name__ == '__main__':
    sys.exit(main())
