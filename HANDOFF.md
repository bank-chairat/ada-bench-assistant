# Ada: handoff for the next chat (2026-12-18)

Read first: PROGRESS.md (notebook, P-xx predictions and results, K-xx findings), DESIGN.md (decisions D1 to D55),
PLAN.md. Work style: research-project-style (prediction + pass rule before every run, HELD/MISSED, misses kept).

## Where things stand
- Detector on our 9 bench test videos: named right 7 to 11% for every model tried (K-26: noise about ±3 points).
  ElectroCom61 photos: 92 to 94%. The gap is domain, not size (P-27, P-30).
- Best video checkpoint so far: runs/pilot_all/weights/epoch10.pt (YOLO11s, 11.0%, 0.45 false boxes per frame).
- Training happens on Kaggle (D54): tools/pack_for_cloud.py, one self-contained %%bash cell, Save & Run All,
  download runs_out.zip from the version's Output tab, score locally with tools/score_checkpoints.py.
- Option B in progress (D55): Wikimedia Commons pictures in data/commons (not in git: data is local only).

## Next steps
1. P-33 scored: MISSED (best 11.2%, commons_s epoch 15); write-up waits for its one-time Commons test score.
2. P-35 HELD: zero-shot YOLOE-26s 2.4% (finds parts, does not know our names). D56 allows YOLOE.
3. P-36 (open): fine-tune YOLOE-26s on the P-34 data on Kaggle (run `yoloe_s`, one GPU). Smoke test locally
   first (train.py docstring), then pack data/kinds_commons, upload, run, score.
4. P-34 not run (Bank chose YOLOE first).
5. Parked: own bench recordings (D43, worth reopening), question answering, live speed.

Tools added 2026-12-18: build_train_set.py --base (start from an earlier set) and checked.txt filtering;
prelabel.py fix accepts addf (boxes as fractions). Work in ~/ada; run Python inside .venv (cd ~/ada && source .venv/bin/activate).

## Rules (from Bank)
No claims without a measurement or a cited source. Bank runs commands and pushes himself. Downloads are
untrusted (own folder, python -I, no third-party code, our own weights only, weights_only=True). No dashes in
documents. No placeholders in pasted commands. No cloud model APIs (the goal is to learn).

## Where we stopped (2026-12-18, late)
- K-30 done: bench test v1 locked (42 frames, 667 parts). commons_s e15 22.2%, YOLOE e0 21.4%, pilot_all e10 7.2%.
  Training pictures that look like bench work are the lever, not the model.
- P-37 written (target bench test >= 27.2%). Round 2 Commons: 121 pictures fetched into data/commons2/train
  (79 uploaders, none in the round 1 Commons test), drafted with commons_s e15, 14 review sheets in
  data/commons2/sheets_review. Two downloads were cut short ("Premature end of JPEG file"): drop them at review.
- Next: attach the sheets (about 5 at a time), Claude writes c2fixes_NN.txt, apply with
  `python -I tools/prelabel.py fix data/commons2/train c2fixes_NN.txt`, Bank spot-checks, then build on top of
  kinds_commons and train like commons_s (YOLO11s, 25 epochs), score with --bench-test data/bench_v1.
