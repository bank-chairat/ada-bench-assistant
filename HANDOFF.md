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
1. Commons train review is DONE: 147 pictures, 103 kept, 44 dropped (fixes_01 to fixes_05 in data/commons).
   data/kinds_commons is built (kinds_paste + 515 Commons copies) and packed to ~/Downloads/ada_cloud.zip.
2. Upload ada_cloud.zip as a new version of the Kaggle dataset ada-cloud, run the commons_s cell (it now uses
   set -e and checks that data_cloud/kinds_commons.yaml exists), about 2 hours.
3. Score: unzip -o ~/Downloads/runs_out.zip, then python -I tools/score_checkpoints.py runs/commons_s; write up P-33.
4. Bank to spot-check a few fixes_04/05 pictures (P-33 says not yet spot-checked).
5. Label data/commons/test once (locked test set from other authors), then score only at milestones.
6. Parked: question answering (RAG) half of Ada; live-speed check with bar cropping; repo off iCloud Desktop.

Tools added 2026-12-18: build_train_set.py --base (start from an earlier set) and checked.txt filtering;
prelabel.py fix accepts addf (boxes as fractions). Run Python inside .venv (source .venv/bin/activate).

## Rules (from Bank)
No claims without a measurement or a cited source. Bank runs commands and pushes himself. Downloads are
untrusted (own folder, python -I, no third-party code, our own weights only, weights_only=True). No dashes in
documents. No placeholders in pasted commands. No cloud model APIs (the goal is to learn).
