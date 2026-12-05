#!/usr/bin/env python3
"""
Focus a tile of Sentinel-1 stripmap raw data (Level-0) into an image.

A simple range-Doppler processor: range compression, Doppler centroid from the
data, small range-migration correction, then azimuth compression with a rate
that changes with range. The azimuth rate depends on the effective satellite
speed, which is only known roughly, so autofocus tries a few values and keeps
the one that gives the sharpest image. The same processor is used for the
uncompressed and the compressed data, so differences between them come from
the compression.

Run with the Python that has sentinel1decoder (the numpy parts need only numpy):
    ~/s1dec_env/bin/python focus.py <file>.dat --overview data/uncompressed/5361_overview.npy
    ~/s1dec_env/bin/python focus.py <file>.dat --line0 12000 --lines 4096 --col0 6000 --cols 8192 --out data/uncompressed/tile_hh
"""
import argparse
import json

import numpy as np

C = 299792458.0
WAVELENGTH = C / 5.405e9


# ---------------------------------------------------------------- processing

def range_compress(raw: np.ndarray, p: dict, pad: bool = True, chunk: int = 512) -> np.ndarray:
    """Matched filter along each line. Output sample m is a target whose echo starts at sample m.

    The transform is zero-padded to the line length plus the chirp length, so the
    convolution is linear. Without that padding it is circular: the first len(rep)
    samples of every line wrap into the last len(rep) output columns, putting
    near-range clutter and its quantization error at far range. Pass pad=False to
    reproduce the old circular behaviour.
    """
    n = raw.shape[1]
    t = np.arange(int(round(p["tp"] * p["fs"]))) / p["fs"]
    rep = np.exp(1j * 2 * np.pi * (p["f0"] * t + 0.5 * p["k"] * t ** 2)) * np.hamming(len(t))
    m = n + len(rep) if pad else n
    h = np.conj(np.fft.fft(rep, m)).astype(np.complex64)
    out = np.empty((raw.shape[0], n), dtype=np.complex64)
    for a in range(0, raw.shape[0], chunk):      # chunked: the padded transform is 2x the tile
        b = min(a + chunk, raw.shape[0])
        blk = np.fft.ifft(np.fft.fft(raw[a:b], m, axis=1) * h[None, :], axis=1)
        out[a:b] = blk[:, :n]
    return out


def estimate_fdc(rc: np.ndarray, prf: float) -> float:
    """Doppler centroid from the average phase step between neighbouring lines."""
    return float(np.angle((rc[1:] * np.conj(rc[:-1])).sum()) * prf / (2 * np.pi))


def azimuth_compress(rc, p, col0=0, fdc=0.0, ka_scale=1.0, sign=-1, rcmc=True, block=256):
    n_az, n_r = rc.shape
    prf = 1.0 / p["pri"]
    f = np.fft.fftfreq(n_az, d=p["pri"])
    u = (f - fdc + prf / 2) % prf - prf / 2          # Doppler relative to the centroid
    rd = np.fft.fft(rc, axis=0).astype(np.complex64)

    cols = col0 + np.arange(n_r)
    rng = C / 2 * (p["t0"] + cols / p["fs"])          # slant range of every column
    if rcmc:   # pull each Doppler line back by its range migration (constant over the tile)
        shift_s = 2 * (WAVELENGTH ** 2 * rng[n_r // 2] * u ** 2 / (8 * p["veff"] ** 2)) / C
        fr = np.fft.fftfreq(n_r, d=1.0 / p["fs"])
        for a in range(0, n_az, 512):
            ph = np.exp(1j * 2 * np.pi * np.outer(shift_s[a:a + 512], fr)).astype(np.complex64)
            rd[a:a + 512] = np.fft.ifft(np.fft.fft(rd[a:a + 512], axis=1) * ph, axis=1)
    for c0 in range(0, n_r, block):
        c1 = min(c0 + block, n_r)
        ka = ka_scale * 2 * p["veff"] ** 2 / (WAVELENGTH * rng[(c0 + c1) // 2])
        rd[:, c0:c1] *= np.exp(sign * 1j * np.pi * u ** 2 / ka).astype(np.complex64)[:, None]
    return np.fft.ifft(rd, axis=0).astype(np.complex64)


def sharpness(img: np.ndarray) -> float:
    i = np.abs(img) ** 2
    return float((i ** 2).mean() / i.mean() ** 2)


def autofocus(rc, p, col0=0, fdc=0.0, scales=np.linspace(0.90, 1.10, 21)):
    """Try both signs and a range of azimuth-rate scales on a piece of the tile."""
    sub = rc[:, :min(rc.shape[1], 2048)]
    best = (-1.0, -1, 1.0)
    for sign in (-1, 1):
        for s in scales:
            score = sharpness(azimuth_compress(sub, p, col0, fdc, s, sign, rcmc=False))
            if score > best[0]:
                best = (score, sign, float(s))
    return best[1], best[2], best[0]


def focus(raw, p, col0=0, fdc=None, ka_scale=None, sign=None, rcmc=True, verbose=True):
    rc = range_compress(raw, p)
    if fdc is None:
        fdc = estimate_fdc(rc, 1.0 / p["pri"])
    if ka_scale is None or sign is None:
        sign, ka_scale, score = autofocus(rc, p, col0, fdc)
        if verbose:
            print(f"  autofocus: sign {sign:+d}, azimuth-rate scale {ka_scale:.3f}, sharpness {score:.1f}")
    if verbose:
        print(f"  Doppler centroid {fdc:.0f} Hz (PRF {1 / p['pri']:.0f} Hz)")
    img = azimuth_compress(rc, p, col0, fdc, ka_scale, sign, rcmc)
    return img, dict(fdc=fdc, ka_scale=ka_scale, sign=sign)


# ------------------------------------------------------------------ reading

def open_scene(path):
    import sentinel1decoder as s1
    from sentinel1decoder import _field_names as fn
    from sentinel1decoder.enums import SignalType
    from sentinel1decoder.utilities import range_dec_to_sample_rate

    l0 = s1.Level0File(path)
    meta = l0.packet_metadata
    sizes = meta.groupby(level=fn.ACQUISITION_CHUNK_NUM_DECODED).size().sort_values(ascending=False)
    chunk = next(c for c in sizes.index if meta.loc[[c]].iloc[0][fn.SIGNAL_TYPE_DECODED] == SignalType.ECHO)
    rows = meta.loc[[chunk]]
    r = rows.iloc[0]
    e = l0.ephemeris.iloc[0]
    vel = np.array([e["X-axis velocity ECEF"], e["Y-axis velocity ECEF"], e["Z-axis velocity ECEF"]], float)
    pos = np.array([e["X-axis position ECEF"], e["Y-axis position ECEF"], e["Z-axis position ECEF"]], float)
    vs = float(np.linalg.norm(vel))
    p = dict(
        fs=float(range_dec_to_sample_rate(r[fn.RANGE_DEC_DECODED])),
        k=float(r[fn.TX_RAMP_RATE_DECODED]), f0=float(r[fn.TX_PULSE_START_FREQ_DECODED]),
        tp=float(r[fn.TX_PULSE_LEN_DECODED]), pri=float(r[fn.PRI_DECODED]),
        t0=float(r[fn.RANK_DECODED]) * float(r[fn.PRI_DECODED]) + float(r[fn.SWST_DECODED]),
        veff=vs * float(np.sqrt(6371e3 / np.linalg.norm(pos))),
        n_lines=len(rows), chunk=int(chunk),
    )
    return l0, rows, p


def read_tile(path, line0, n_lines, col0, n_cols):
    l0, rows, p = open_scene(path)
    raw = l0._decoder.decode_packets(rows.iloc[line0:line0 + n_lines])   # internal call, decodes only this slice
    return raw[:, col0:col0 + n_cols].astype(np.complex64), p


def overview(path, block=2048, group=64, rdown=8):
    """Coarse picture for choosing a tile. Range compressed, averaged over lines, so land and sea show but ships do not."""
    l0, rows, p = open_scene(path)
    out = []
    for s in range(0, len(rows) - block + 1, block):
        rc = range_compress(l0._decoder.decode_packets(rows.iloc[s:s + block]).astype(np.complex64), p)
        i = (np.abs(rc) ** 2).reshape(block // group, group, -1).mean(1)
        out.append(i[:, :i.shape[1] // rdown * rdown].reshape(i.shape[0], -1, rdown).mean(2))
        print(f"  overview {s + block}/{len(rows)} lines")
    return np.vstack(out), p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("l0_dat")
    ap.add_argument("--overview", help="save a coarse overview (.npy) and stop")
    ap.add_argument("--line0", type=int, default=0)
    ap.add_argument("--lines", type=int, default=4096)
    ap.add_argument("--col0", type=int, default=0)
    ap.add_argument("--cols", type=int, default=8192)
    ap.add_argument("--out", help="prefix for the raw tile, focused image and parameters")
    ap.add_argument("--like", help="prefix of another tile whose focus settings to reuse (skips autofocus)")
    args = ap.parse_args()

    if args.overview:
        ov, p = overview(args.l0_dat)
        np.save(args.overview, ov.astype(np.float32))
        print(f"saved {args.overview} {ov.shape}; each row = 64 lines, each column = 8 samples")
        return
    raw, p = read_tile(args.l0_dat, args.line0, args.lines, args.col0, args.cols)
    print(f"tile {raw.shape}, params {json.dumps(p)}")
    if args.like:
        q = json.load(open(args.like + "_params.json"))
        img, info = focus(raw, p, col0=args.col0, fdc=q["fdc"], ka_scale=q["ka_scale"], sign=q["sign"])
    else:
        img, info = focus(raw, p, col0=args.col0)
    if args.out:
        np.save(args.out + "_raw.npy", raw)
        np.save(args.out + "_img.npy", img)
        json.dump(dict(p, **info, line0=args.line0, col0=args.col0), open(args.out + "_params.json", "w"))
        print(f"saved {args.out}_raw.npy, _img.npy, _params.json")


if __name__ == "__main__":
    main()
