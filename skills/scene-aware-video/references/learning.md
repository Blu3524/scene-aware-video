# Learn a correction and test it on unseen takes

The trainable part is a small supervised ridge regression model. It estimates the remaining level error after rendering, with a separate bias per environment and a shared slope in log distance. It changes the gain of the dry and reflected voice together. It cannot train speech emotion, predict a room from pixels, or update a video model.

## Prepare aligned evidence

1. Compare reference and baseline **videos** first. Fix shot order, drift, framing, speech timing and actor delivery. Inspect gestures, onset and tails by ear and by frame. Summary flags are prompts for review.
2. Use isolated, aligned reference recordings and uncorrected baseline renders of the same dry performances. Use consistent gain staging, channel layout and no ambience, other voices or limiting. Verify that `global_trim_db` is zero. A statement from a new performance is unsuitable even if it has the same words. For unavailable stems, use human feedback on the plan and skip fitting.
3. Reserve different original recordings for validation before fitting. Assign all variants from the same take to the same source and split. Mark constant-distance windows containing actual voiced audio. Exclude scene changes, unmatched silences, busy tails and clipped intervals. Keep at least two distinct training distances per room, three training windows overall and at least one held-out example per room inside its training range. More independent takes are preferable.
4. Generate reports for the isolated recordings. One report can carry multiple non-overlapping labels.

```sh
python scripts/compare.py target-A.wav baseline-A.wav a.json --step 0.25 --dialogue
python scripts/compare.py target-B.wav baseline-B.wav b.json --step 0.25 --dialogue
```

A minimal `pairs.json` follows. Set the confirmation only after checking the recordings.

```json
{
  "aligned_isolated_speech": true,
  "pairs": [
    {"source_id":"take-A","split":"train","report":"a.json","start_s":0,"end_s":1,"room":"room","distance_m":1},
    {"source_id":"take-A","split":"train","report":"a.json","start_s":1,"end_s":2,"room":"room","distance_m":2},
    {"source_id":"take-A","split":"train","report":"a.json","start_s":2,"end_s":3,"room":"room","distance_m":4},
    {"source_id":"take-B","split":"holdout","report":"b.json","start_s":0,"end_s":1,"room":"room","distance_m":3}
  ]
}
```

```sh
python scripts/learn.py pairs.json gain.json
python scripts/scene.py render plan.json revised.wav --model gain.json
python scripts/compare.py target-B.wav revised.wav validation.json --dialogue --step 0.25
```

The validation plan here must describe take B. Fit on **reference minus baseline** RMS in dB. Correction is bounded to ±6 dB, held at the edges of the training range and zero in unseen environments. The trainer rejects overlapping windows, shared report copies or source IDs across splits, flagged timing mismatches, and models without aggregate validation improvement or with a worse room. A report cannot prove that independently named files are truly separate recordings.

The reported holdout metric estimates improvement on window medians. Re-render the actual held-out sequence and check the new errors, peaks, timbre, pitch contour, pauses and room tails. Use fresh test takes after repeated tuning. Keep the original mix if a lower number makes dialogue less intelligible. For generator fine-tuning, a compatible training backend, rights-cleared dataset, separate test set and explicit resource budget are needed. Keep reference media, voices and per-project models private unless their release is authorized.
