# Ada: handoff for the next chat (2026-12-20)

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

## Where we stopped (2026-12-20)
- **Live camera and sources (K-37 to K-41, D60, D61):** part numbers are drawn on the video. `python -m ada.run --weights
  runs/commons_s/weights/epoch15.pt --rag` starts with no source; the source menu (key S) lists the cameras Chrome sees
  and the videos in `data/videos`. Chrome captures the camera (OpenCV from Terminal cannot see Continuity Camera), so the
  iPhone works through Chrome when macOS offers it. Videos can be uploaded, renamed, shown in Finder and deleted
  (moved to `data/videos/removed/`). Nothing from a camera is saved (D43). The page refuses requests from other sites.
- **Menus:** quiet native style (13 px, tight rows, no icons, no shadow) after Bank found the first versions too bold.
- **Open:** K-39 (does the background look cause the stutters?) has a written prediction but no runs yet. The iPhone
  did not show up today (macOS offered only the built in camera). Duet's LCD note is not on GitHub yet.
- **Next (Bank):** improve the detector. Live boxes are often wrong (a keyboard taken for a board); bench test v1 says
  commons_s names about 22% right. P-38 (commons3_s, train with `--data data_cloud/kinds_commons3.yaml`) is waiting on
  Kaggle.

## Where we stopped (2026-12-19, evening)
- **Interface:** done for now. IBM Plex Sans, one weight, monotone; video first with a small control bar in its
  corner; parts strip under the video (pull up for more rows, page buttons); chat on the right (drag to resize or
  close); keys Space, R, C, number keys, /2 and /c. Small screens show "Mobile view is in development".
- **Chat (all measured, see PROGRESS P-39 to P-45, K-33 to K-36):** qwen3.5:4b stays (the 2B lost 9 answers, P-39).
  Colour codes by rule; the checker compares values with units (P-40). Fresh locked set 23/24 (P-41). Boards and chips
  are looked at in the background and named only "Arduino Uno" or "ATmega328P" (P-42, P-43, K-35). Answers have no
  percentages (K-33). Six sourced notes added, 12/12 on their locked set (P-44). Wiring questions get up to five lines,
  9/9 (P-45). Questions after the video ends see the last frame (K-36).
- **Open:** the LCD note should list each pin on its own (the model counted D4 to D7 wrongly; the checker refused it).
  P-38 (commons3_s) still has to run on Kaggle; its prediction is written. The fresh sets (P-41, P-44, P-45) are
  scored and closed: new fixes need new questions.

## Where we stopped (2026-12-18, late)
- K-30 done: bench test v1 locked (42 frames, 667 parts). commons_s e15 22.2%, YOLOE e0 21.4%, pilot_all e10 7.2%.
  Training pictures that look like bench work are the lever, not the model.
- P-37 written (target bench test >= 27.2%). Round 2 Commons: 121 pictures fetched into data/commons2/train
  (79 uploaders, none in the round 1 Commons test), drafted with commons_s e15, 14 review sheets in
  data/commons2/sheets_review. Two downloads were cut short ("Premature end of JPEG file"): drop them at review.
- Next: attach the sheets (about 5 at a time), Claude writes c2fixes_NN.txt, apply with
  `python -I tools/prelabel.py fix data/commons2/train c2fixes_NN.txt`, Bank spot-checks, then build on top of
  kinds_commons and train like commons_s (YOLO11s, 25 epochs), score with --bench-test data/bench_v1.
