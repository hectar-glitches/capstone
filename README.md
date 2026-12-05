# Too Much Data, So Little Space

Code for my Minerva University capstone (advisor Prof. Zoogman). The project measures
how much Sentinel-1's on-board compression costs vessel detection.

Sentinel-1 compresses its raw radar echoes on board with FDBAQ (Flexible Dynamic Block
Adaptive Quantization) before sending them to the ground. ESA has released Sentinel-1C
and 1D stripmap data that never went through FDBAQ (Azcueta et al., 2026). This repo
compresses those raw echoes with a reimplemented FDBAQ encoder at eight settings, focuses
every version with the same processor, and counts the vessels a CFAR detector can no
longer find.

The paper draft is in `paper/`. The target venue is IGARSS 2027.

`docs/chirp_to_ship.html` is an interactive page for non-specialists. It follows one
radar pulse from the satellite to the sea and back, through compression and focusing, to
a detected ship. Open it in any browser.

## Main results

Results come from 26 tiles in four scenes, with 1,830 reference vessels.

| Result | Value |
|---|---|
| Quality needed to keep vessel loss at or below 5% | 19.8 dB (95% interval 17.0 to 21.9 dB) |
| Quality at the setting that matches Sentinel-1 today (co-pol) | 13.2 to 13.4 dB |
| Vessels lost at that setting, co-pol | 12.7% (138 of 1,083) |
| Vessels lost at that setting, cross-pol | 4.4% (33 of 747) |
| Worst scene (F846, co-pol) | 25.6% lost |
| Spread in required quality between scenes | 7.7 dB, or 6.1 dB with the same vessels in every scene |

Quality here is the signal-to-quantization-noise ratio (SQNR) of the raw samples, in dB.
The 5% target comes from the Sentinel-1 Next Generation requirement to detect 95% of
15 m ships (Zonno et al., 2019).

## How the pipeline works

1. `fdbaq.py` quantizes raw I/Q samples in blocks of 256 along each echo line. It uses
   the decoding tables, Huffman code lengths and simple-reconstruction path from the
   Sentinel-1 Level-0 specification. The specification only defines decoding, so the
   encoder picks the scale factor nearest each block's standard deviation. That rule is
   an assumption.
2. `focus.py` is a range-Doppler processor. It does range compression (zero-padded),
   Doppler centroid estimation, range migration correction and azimuth compression.
   Focus parameters are fitted once on the uncompressed tile and reused for every
   compressed version.
3. `cfar.py` is a cell-averaging CFAR detector. The paper uses guard 6, training ring 12,
   a 13 dB threshold, a two-pixel minimum object, merge distance 12 and a 12-pixel match
   radius.
4. `real_test.py` runs one tile through the eight settings (BRC 4 down to BRC 0, then
   BRC 0 with the scale factor raised 1.5, 2 and 3 times). It records measured quality
   and whether each reference vessel survives.
5. `fit_clean.py` fits a logistic model of vessel loss on quality and vessel contrast,
   solves for the quality that gives 5% loss, and bootstraps whole tiles for the
   interval.

## Setup

You need Python 3 with numpy, scipy and matplotlib, plus
[sentinel1decoder](https://github.com/Rich-Hall/sentinel1decoder) for reading Level-0
files. The scripts that download data also need the AWS CLI and S3 keys for the
Copernicus Data Space (eodata endpoint).

```
python3 -m venv ~/s1dec_env
~/s1dec_env/bin/pip install numpy scipy matplotlib sentinel1decoder
```

The uncompressed products live at
`s3://eodata/Sentinel-1/SAR/S1CD_Uncompressed/` on
`https://eodata.dataspace.copernicus.eu`. One scene is about 4.6 GB per polarization.

## Reproducing the results

Smoke test without downloading anything:

```
python3 make_test_tile.py
python3 real_test.py data/test_tile
```

Check the quantizer against the published SQNR rule on a real file:

```
~/s1dec_env/bin/python validate_quantizer.py data/uncompressed/<scene>/<file>.dat
```

Find and test new sites (downloads, picks sea tiles, runs the ladder):

```
~/s1dec_env/bin/python run_sites.py --max-sites 2
```

Rebuild the corpus used in the paper. This re-cuts the same tiles from the positions in
each tile's `_params.json` and writes to `data/clean/`. It is resumable, and it deletes
each scene once its tiles are done.

```
~/s1dec_env/bin/python reprocess.py
```

Fit the model and get the required quality:

```
python3 fit_clean.py --boot 2000
```

The paper uses 2,000 bootstrap resamples. The script default is still 1,000, which
gives 17.1 to 21.8 dB instead of 17.0 to 21.9 dB.

## Figures

All figure scripts read `data/clean/*_ladder.json` and write to `paper/`.

| Script | Figure |
|---|---|
| `cfar_fig_data.py`, then `cfar_fig.py` | How the detector decides on one vessel |
| `boot_dump.py`, then `boot_fig.py` | How the bootstrap interval is built |
| `plot_curves.py` | Vessels lost against quality, one curve per scene |
| `contrast_fig.py` | Share lost at BRC 0 by vessel contrast |
| `chipfig.py` | One patch of sea at four settings |

## Side experiments

These scripts back the Discussion section. Most ran on one tile (EE95, HH, tile 1).

- `bridge_test.py` compares real FDBAQ error, white noise in the raw data at the same
  energy, and white noise added to the focused image.
- `footprint_test.py`, `split_test.py`, `map_test.py`, `errfactor_test.py` and
  `contrast_split.py` test why real error costs more than white noise of the same
  energy. The idea that a vessel raises its own block's scale factor was tested here and
  rejected.
- `contrast_decomp.py` splits the difference between scenes into a vessel part and a
  sea part.
- `wrap_test.py` and `refocus.py` belong to the fix for the circular FFT in range
  compression, which affected 51% of vessels before it was fixed.
  `focus_circular_backup.py` keeps the old version for comparison.

## Older work

The October proposal planned a broader benchmark. These files come from that stage and
are not used in the paper.

- `baq.py`, `jp2.py`, `bench.py` (BAQ, JPEG2000 and FDBAQ on focused Savannah chips)
- `TerraFM/`, `terrafm_test_run.py`, `schema.sql` (learned embeddings and the AIS database)
- `survey.py`, `extract_chip.py`, `detect_vessels.py`, `demo.py`, `figure_chip.py`,
  `search_scenes.py`, `probe_safe.py`, `quicklook.py`, `compare_scene.py`
- `noise_test.py`, `regress.py`, `regress_interior.py`, `plot_loss.py` (added-noise
  tests and fits on the corpus before the range-compression fix)

`PROVENANCE.md` records where the Savannah chips came from. `PROGRESS.md` is the
project log.

## Known gaps

- Each setting applies one bit-rate code to a whole tile. The real encoder picks a code
  per block, so the loss at today's setting may differ on the satellite.
- Detection runs on single-look stripmap images. Operational products are multilooked,
  and most maritime monitoring uses IW mode.
- The detector settings have not yet been varied in a sensitivity check.
- `data/` is gitignored, so the tile positions and results in `data/clean/` (about
  400 KB) are not in the repo yet.

## Use of AI

I used Claude (Anthropic) to help write the figure scripts and some analysis scripts,
to debug, and to revise the paper. I checked every number against the pipeline outputs.
