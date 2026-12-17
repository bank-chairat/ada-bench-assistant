# Ada: handoff for the next chat (2026-12-16)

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
1. Score the Kaggle run commons_s (P-33) when it finishes.
2. Keep labeling data/commons/train: send review pictures 20 at a time; the chat writes fixes_NN.txt;
   apply with: python -I tools/prelabel.py fix data/commons/train data/commons/fixes_NN.txt
3. Label data/commons/test once (locked test set from other authors), then score only at milestones.
4. Parked: question answering (RAG) half of Ada; live-speed check with bar cropping; repo off iCloud Desktop.

## Rules (from Bank)
No claims without a measurement or a cited source. Bank runs commands and pushes himself. Downloads are
untrusted (own folder, python -I, no third-party code, our own weights only, weights_only=True). No dashes in
documents. No placeholders in pasted commands. No cloud model APIs (the goal is to learn).
