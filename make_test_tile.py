"""Build a small synthetic tile so the pipeline can be smoke-tested without a download.

Point targets are written into the raw data with the same chirp and azimuth-rate
model that focus.py matches, so they focus properly. Amplitudes are spread so the
tile has both faint and bright vessels.
"""
import json
import numpy as np

C = 299792458.0
LAM = C / 5.405e9


def build(n_az=1024, n_r=1024, n_targets=24, seed=1, counts=30.0, out="data/test_tile"):
    p = dict(fs=46.9e6, k=9.4e12, f0=-20e6, tp=4.26e-6, pri=6.0e-4,
             t0=0.006, veff=7200.0, n_lines=n_az, chunk=0)
    sign, col0, fdc, ka_scale = -1, 0, 0.0, 1.0
    rng = np.random.default_rng(seed)

    raw = (rng.standard_normal((n_az, n_r), dtype=np.float32)
           + 1j * rng.standard_normal((n_az, n_r), dtype=np.float32)).astype(np.complex64)

    t = np.arange(int(round(p["tp"] * p["fs"]))) / p["fs"]
    rep = np.exp(1j * 2 * np.pi * (p["f0"] * t + 0.5 * p["k"] * t ** 2)).astype(np.complex64)
    L = len(t)
    slant = C / 2 * (p["t0"] + (col0 + np.arange(n_r)) / p["fs"])
    aperture = 300 * p["pri"]

    rows = np.linspace(180, n_az - 180, n_targets).astype(int)
    cols = rng.integers(60, n_r - L - 60, n_targets)
    amps = np.logspace(np.log10(0.04), np.log10(0.45), n_targets)
    rng.shuffle(amps)
    for r, c, amp in zip(rows, cols, amps):
        ka = 2 * p["veff"] ** 2 / (LAM * slant[c])
        ta = (np.arange(n_az) - r) * p["pri"]
        az = amp * np.exp(1j * np.pi * sign * ka * ta ** 2) * (np.abs(ta) <= aperture / 2)
        raw[:, c:c + L] += np.outer(az.astype(np.complex64), rep)

    raw *= counts   # put the samples on the scale of real raw counts, so FDBAQ is not floored

    import focus as F
    img, info = F.focus(raw, p, col0=col0, fdc=fdc, ka_scale=ka_scale, sign=sign, verbose=False)
    np.save(out + "_raw.npy", raw)
    np.save(out + "_img.npy", img)
    json.dump(dict(p, **info, line0=0, col0=col0), open(out + "_params.json", "w"))
    print("saved %s (%d by %d, %d targets)" % (out, n_az, n_r, n_targets))
    return img


if __name__ == "__main__":
    img = build()
    from noise_test import objects
    got = objects(np.abs(img), 6, 12, 13.0, 12, 2)
    print("CFAR finds %d objects in the clean synthetic image" % len(got))
