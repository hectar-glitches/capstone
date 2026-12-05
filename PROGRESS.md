# Capstone progress log

Newest entries at the top. Dates before 15 Nov are rebuilt from file dates and chat history, so treat them as approximate.

## Current question

ESA and Aresys propose raising FDBAQ's lowest thresholds so fewer bits go to very dark water (Azcueta et al. 2026, under consideration for Sentinel-1C and 1D). Does that cost vessel detections, especially of vessels with no AIS? What quality floor keeps the loss at 5% or less?

## Open next steps

- [ ] Send the email to Navas-Traver (and Azcueta if his address is in the PDF), cc Guccione and Prof. Zoogman
- [ ] Register on Copernicus Data Space and make S3 keys
- [ ] Free disk space (the Mac is too full for Claude's local workspace, which needs about 17 GB), including deleting the 4681 and 2228 zips
- [ ] Fix `fdbaq.py`: 256-sample blocks along echo lines, Huffman bit counts, the weak-signal reconstruction bug
- [ ] Download the uncompressed doldrums scene (AF1E) and check the quantizer against SQNR ≈ 6.09R − 2.03 dB
- [ ] Get the encoder's selection rule (from the authors, or worked out from a normal Level-0 product) and reproduce ESA's numbers
- [ ] Add the Adriatic scene and wind speeds per scene
- [ ] Write the methods and results sections

## 18 Nov 2026

- Drafted the email to the 2026 paper's authors.
- Started this log. It hadn't been kept before now.

## 17 Nov 2026

- Ran the fine sweep on two scenes, Gulf of Guinea (4681) and Norway (2228). 805 vessels tested, 575 detectable before any added noise.
- Fixed the nodata filter (it was throwing out dark VH water) and masked neighbouring vessels so crowded water isn't mistaken for land.
- Kept downloaded data out of git (`data/` in `.gitignore`).

Results, share of detectable vessels lost:

| SQNR (dB) | 28 | 16 | 13.4 (today) | 12 | 10 | 8 | 3.2 (proposal) |
|---|---|---|---|---|---|---|---|
| VH, all (n=322) | 1% | 3% | 4% | 4% | 6% | 9% | 18% |
| VV, all (n=253) | 0% | 1% | 1% | 2% | 2% | 4% | 8% |

- No AIS match, VH (n=166): 7% today, 11% at 10 dB, 34% at the proposal.
- AIS-matched, VH (n=156): about 0% today, 2% at the proposal.
- No AIS match, VV (n=109): 2% today, 16% at the proposal.
- Gulf of Guinea loses more than Norway (VH, 5% to 25% vs 2% to 13%).
- Loss is about faintness. Vessels within 5 dB of the detection threshold lose half or more, and vessels 9 dB or more above it lose nothing.
- Floor that holds loss near today's: about 12 dB in VH, about 10 dB in VV. The conservative 95% bound puts VH at 16 dB.

Limits: the added noise is uniform, it sits on top of data that was already compressed, the 13.4 and 3.2 dB levels come from published figures, and there are only two scenes.

## 15 to 16 Nov 2026

- Got SARFish from Hugging Face and the xView3 validation labels.
- Wrote `probe_safe.py` and rewrote `survey.py` to read scenes straight from the zip.
- Fixed `cfar.py` clustering so it uses its arguments.
- Wrote `noise_test.py`. It adds noise at the level each setting implies around each labelled vessel, runs CFAR 25 times, and counts how often the vessel is still found.
- First result on an Iceland chip, 3 vessels (8, 10, 17 m), detection fell to a quarter of runs at 3.2 dB.
- Fixed bugs on the way: survey opened the mask file, the median was used as the mean, the peak window was too big, and the reference set was the detector's own output (switched to SARFish labels).

## Late Oct to early Nov 2026

- Narrowed the project from general SAR compression to FDBAQ, after reading the 2015 FDBAQ paper and Azcueta et al. 2026.
- Found ESA's uncompressed Level-0 release (s3://eodata/Sentinel-1/SAR/S1CD_Uncompressed/).
- Found author contacts.
- Wrote the rough-draft outline (Claude Docs) and the abstract.

## 28 to 30 Oct 2026

- Wrote the proposal (`docs/capstone_proposal.tex`) and the deck.
- Built `detect_vessels.py`, `demo.py`, `figure_chip.py`, and the BAQ vs FDBAQ vs JPEG2000 benchmark (`bench.py`).

## 18 to 23 Oct 2026

- Picked the Savannah scene (see `PROVENANCE.md`), cut chips, and wrote first versions of `baq.py`, `jp2.py`, `fdbaq.py`.

## 10 Oct 2026

- Got TerraFM running end to end (768-dim embeddings) and drafted `schema.sql`.
