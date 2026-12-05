#!/usr/bin/env python3
"""
Decode a slice of an uncompressed Sentinel-1 Level-0 file and check fdbaq.py on it.

Run it with the Python that has sentinel1decoder, from the capstone folder:
    ~/s1dec_env/bin/python validate_quantizer.py data/uncompressed/AF1E/<file>.dat --save data/uncompressed/AF1E_vv.npy

It prints what the file holds (BAQ mode, swath, size), then runs the FDBAQ
quantizer at each bit-rate code and compares the quality (SQNR) with the rule
SQNR = 6.093*R - 2.03 dB, where R is Huffman bits per real sample (no headers).
"""
import argparse

import numpy as np

import fdbaq as f


def check_quantizer(x: np.ndarray, block_size: int = 256) -> None:
    i, q = x.real.astype(np.float64), x.imag.astype(np.float64)
    sig = f.joint_sigma(i, q, block_size)
    print(f"  slice {x.shape[0]} lines x {x.shape[1]} samples, block sigma: median {np.median(sig):.1f}, "
          f"5th to 95th percentile {np.percentile(sig, 5):.1f} to {np.percentile(sig, 95):.1f}")
    print("  BRC  levels  R (bits/real)  SQNR dB  rule dB  difference  median THIDX  blocks in simple mode")
    for brc in range(5):
        im, isg, it = f.encode_plane(i, brc, block_size, 1.0, sigma=sig)
        qm, qsg, qt = f.encode_plane(q, brc, block_size, 1.0, sigma=sig)
        rec = f.decode_plane(im, isg, it, brc, block_size) + 1j * f.decode_plane(qm, qsg, qt, brc, block_size)
        err = (np.abs(x - rec) ** 2).sum()
        sqnr = 10 * np.log10((np.abs(x) ** 2).sum() / err) if err > 0 else np.inf
        lens = np.array(f.HUFFMAN_LEN[brc])
        r = (lens[im].mean() + lens[qm].mean()) / 2
        rule = 6.093 * r - 2.03
        simple = (it <= f.SIMPLE_THIDX_MAX[brc]).mean()
        q_txt = "exact" if err == 0 else f"{sqnr:5.1f}"
        d_txt = "    -" if err == 0 else f"{sqnr - rule:+5.1f}"
        print(f"  {brc}    {len(lens):2d}      {r:5.2f}         {q_txt:>5}    {rule:5.1f}    {d_txt}"
              f"        {int(np.median(it)):3d}           {simple:5.1%}")


def load_slice(path: str, n_lines: int, n_samples: int, col0: int):
    import sentinel1decoder as s1
    from sentinel1decoder import _field_names as fn
    from sentinel1decoder.enums import SignalType

    l0 = s1.Level0File(path)
    meta = l0.packet_metadata
    sizes = meta.groupby(level=fn.ACQUISITION_CHUNK_NUM_DECODED).size().sort_values(ascending=False)
    chunk = next(c for c in sizes.index if meta.loc[[c]].iloc[0][fn.SIGNAL_TYPE_DECODED] == SignalType.ECHO)
    rows = meta.loc[[chunk]]
    first = rows.iloc[0]
    print(f"file: {path}")
    print(f"  packets {len(meta)}, acquisition chunks {len(sizes)}, using chunk {chunk} with {len(rows)} echo lines")
    print(f"  BAQ mode {first[fn.BAQ_MODE_DECODED]}, swath {first[fn.SWATH_NUM_DECODED]}, quads {first[fn.NUM_QUADS_DECODED]}")
    start = max(0, (len(rows) - n_lines) // 2)
    # decode_packets is the decoder's internal call, used here to decode only a slice of the chunk
    x = l0._decoder.decode_packets(rows.iloc[start:start + n_lines])
    if col0 < 0:
        col0 = max(0, (x.shape[1] - n_samples) // 2 // 256 * 256)
    x = x[:, col0:col0 + n_samples]
    print(f"  decoded slice {x.shape}, columns from {col0}, max |value| {np.abs(x).max():.0f}, "
          f"integer valued: {bool(np.all(x.real == np.rint(x.real)))}")
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("l0_dat")
    ap.add_argument("--lines", type=int, default=1000)
    ap.add_argument("--samples", type=int, default=4096)
    ap.add_argument("--col0", type=int, default=-1, help="first sample to keep (default: middle of the line)")
    ap.add_argument("--save", help="also save the decoded slice as complex64 .npy")
    args = ap.parse_args()

    x = load_slice(args.l0_dat, args.lines, args.samples, args.col0).astype(np.complex64)
    if args.save:
        np.save(args.save, x)
        print(f"  saved {args.save}")
    check_quantizer(x)


if __name__ == "__main__":
    main()
