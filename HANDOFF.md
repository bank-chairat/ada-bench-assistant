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
1. Kaggle run commons_s (P-33) is training on the FIRST-pass Commons labels (103 pictures). Score it when done:
   unzip -o ~/Downloads/runs_out.zip, then python -I tools/score_checkpoints.py runs/commons_s; write up P-33.
2. Labels were re-checked after a spot-check (fixes_06 to fixes_08): 84 Commons pictures kept. P-34 is written.
   After scoring P-33: rm -rf data/kinds_commons, rebuild with build_train_set.py --base data/kinds_paste
   --ready commons=data/commons/train --repeat commons=5, repack, upload, run with --name commons_s2.
3. Commons test key is locked (K-28, 31 pictures). Score the best checkpoint of P-33 and P-34 once with
   python -m tools.score_detections WEIGHTS --crop-bars --commons-test data/commons/test
4. Repo now lives at ~/ada (D26). The old ~/Desktop/ada-bench-assistant copy can be deleted once P-33 is scored from ~/ada.
5. Parked: question answering (RAG) half of Ada; live-speed check with bar cropping.

Tools added 2026-12-18: build_train_set.py --base (start from an earlier set) and checked.txt filtering;
prelabel.py fix accepts addf (boxes as fractions). Work in ~/ada; run Python inside .venv (cd ~/ada && source .venv/bin/activate).

## Rules (from Bank)
No claims without a measurement or a cited source. Bank runs commands and pushes himself. Downloads are
untrusted (own folder, python -I, no third-party code, our own weights only, weights_only=True). No dashes in
documents. No placeholders in pasted commands. No cloud model APIs (the goal is to learn).
