# Ada: progress notebook

What we checked, what we found, and what it led to, in the order it happened.
The current design is in [DESIGN.md](DESIGN.md). Decision IDs (D1, D2, ...) refer to it.

Rules for this notebook:
- Every check gets an ID (K-xx). Every prediction (P-xx) is written **before** the run,
  with a pass rule, then scored **held** or **missed**. Misses stay on record.
- Only our own measurements or sources we opened count as facts. Everything else is marked
  *from memory*, *assumption* or *lead*.
- Mistakes are corrected in place, with a note.

## Pick-up card
- **Where things stand (2026-12-14):** M1, M2, M3 done; M4 nearly done; M5 started.
  - **Seeing:** `runs/kinds_mix` (YOLO11n, pretrained via D42, trained on our kinds D44 with ElectroCom61 +
    AI Breadboard + Resistor Detection): 90.6% named right on our ElectroCom61 test, **8.0% on our 9 videos**
    (see the correction table below). Main false alarms: text on screens (K-21), hands (K-20), boards in pieces.
  - **Tags:** IouTracker (D45, D47, D50), 18.1 new tags per min on falcon_blink (from 52.9). Grouped display
    (D46, P-23). Ada shows parts at conf 0.4 (D49).
  - **Speed:** 29.8 ms per frame on the M1 GPU when plugged in (P-18); speed runs only on AC power.
  - **Run Ada:** `python -m ada.run VIDEO --weights runs/kinds_mix/weights/best.pt`
- **Next:** labeling plan for extra training frames plus "nothing here" negatives (PLAN.md, Next session).
- Earlier pick-up notes, oldest first:
- **Where things stand (2026-11-25, last session):** planning done; **M1 complete**; M2 in progress.
  `mit_sp3` answer key complete. `mit_sp2`: frames picked with Bank's three bench stretches, Claude's
  draft (with individual LEDs in 6 frames) merged; Bank was confirming drafts, last seen at
  **13/18 labeled, 5 drafts to check**. Decisions D1 to D35 in DESIGN.md; D36 (display grouping)
  parked as an open question.
- **`mit_sp2` answer key complete (2026-12-11).** Both dev tutorial videos labeled.
- **M2 test set: 9 dev videos labeled (2026-12-11).** Bank chose to start M3 now (thin kinds reported as "too few to judge"; add videos later).
- **M3 task 1 done (2026-12-11):** group split made, leak check PASS. Task 3 decided: D41, train from scratch. Task 2 done: 61 classes mapped (`catalog/electrocom61_to_kind.json`, `ada/label_mapper.py`); 5 hidden. Next: task 4, install Ultralytics and train.
- Mistake/limit (2026-12-11): first smoke run (batch 8, 2 loader workers) ran the Mac out of memory with VS Code
  and Chrome open (Terminal 3.75 GB). Defaults changed to batch 4, workers 0. Real cause: disk nearly full
  (0.7 GB free, so no room to swap); Bank freed ~30 GB (simulators, caches, an old download).
- Smoke run (2026-12-11): Ultralytics 8.4.234, torch 2.15.0, MPS on M1. 1 epoch on 10% of train = 0.009 h
  (32 s) incl. 10 s validation on all 356 valid images. Scores all 0, as expected after 1 epoch from scratch.
  Rough estimate (one short run, first-epoch overhead included): ~4 min per full epoch, so 150 epochs ~10 h.
- **CORRECTION (2026-12-13):** every "all videos", by-type, by-kind and by-size number from
  `score_detections` before today counted 17 frames twice: it read merge_draft's `*.bak.json` backups as
  well as the keys (170 frames reported; the 9 keys hold 153). Per-video lines were right. Fixed (backups
  skipped, test added). **Rescored 2026-12-13** (153 frames, 538 parts); every verdict is unchanged:
  | run | named right (was) | found (was) | invented/frame |
  |---|---|---|---|
  | scratch_n | 2.2% (2.2%) | 2.4% (2.3%) | 0.42 |
  | scratch_n conf 0.05 (P-09) | 3.2% (3.1%) | 4.6% (4.5%) | 3.67 |
  | scratch_n 1280 px (P-10) | 0.9% (0.9%) | 1.1% (1.1%) | 1.81 |
  | pre_n (P-11) | 5.2% (5.0%) | 6.5% (6.3%) | 0.51 |
  | kinds_mix (P-13) | 8.0% (7.7%) | 9.3% (9.0%) | 1.05 |
  | kinds_mix 1280 px (P-14) | 4.6% (4.5%) | 5.4% (5.2%) | 1.39 |
  P-12 corrected: median video part 0.401% (was 0.458%), ElectroCom61 parts **8.5x** larger (was 7.5x); medium
  video parts 120 (was 139). (b) with pre_n: medium+large 28/194 = 14.4% vs tiny+small 0/344: gap 14.4 points,
  still MISSED. Resistors on video unchanged (kinds_mix 5/30). P-01 gaps: 66.8 / 86.9 / 82.6 points.
  New: scratch_n on ElectroCom61 by size: small 45.5%, medium 72.7%, large 81.3%.
  Older numbers further down are left as first written; this table supersedes them.
- **P-01 HELD, P-09 and P-10 MISSED (2026-12-11):** from scratch is 69% on ElectroCom61 but 2% on bench
  video; not confidence, not plain enlarging. **P-11 MISSED (2026-12-12):** pretrained 92% on ElectroCom61 but 5% on video; only big things found.
  P-12: video parts 7.5x smaller, but same-size parts still 0%. K-15/K-16: ElectroCom61 shows loose parts; our videos show parts in circuits. D43 (no own recordings),
  D44 (train on kinds). P-13 MISSED (8.0% after correction, resistors 5/30), P-14 MISSED (1280 px worse). Bank chose option 2 first (build the demo with the
  current detector, then label frames from other videos). M3 closed with `YoloDetector` in Ada
  (`python -m ada.run VIDEO --weights runs/kinds_mix/weights/best.pt`). On the M1 GPU with the resize fix: 29.8 ms per
  frame (P-18), under the 30 fps budget on this 15 fps video. Next: M4 (steady tags; D36 display). M5 leads: resize 12 ms, then detect 21 ms.
- **P-08 HELD (mAP50 0.685 on valid).** M3 task 5: `tools/score_detections.py` written (5 rule tests + an
  end-to-end run with a fake model). Next: Bank runs it, then P-01 is scored.
- Full run `scratch_n` started 2026-12-11 15:23 (overnight, caffeinate). 188 batches per epoch, so batch 8
  (the older train.py; batch 4 version not moved in), 0 loader workers, 2.2 GB GPU memory, 1.3 it/s
  (~2.6 min per epoch incl. validation, so ~6.5 h for 150). Notes: MPS warns that two operations are not
  deterministic (results may differ slightly on a rerun); Ultralytics wrote its labels cache into the
  download folder (`.../test/labels.cache`), used for both train and val because both lists start there.
- **`bigclive_20190203` and `bigclive_20200609` answer keys complete (2026-12-11).** Both dev (drafted by Claude, checked by Bank). Locked group: only the exit sign `bigclive_20181108` (downloading), for Bank to label alone.
- **Very next task:** find videos beyond MIT (unboxing, repair, and the locked set from other creators).
- **Open predictions:** P-01, P-04.

## Contents
- [Session 1 (2026-11-23): design](#session-1-2026-11-23-design)
- [Checks](#checks)
- [Predictions](#predictions)
- [Mistakes and corrections](#mistakes-and-corrections)
- [Next steps](#next-steps)

## Session 1 (2026-11-23): design
Design talk, step by step. Each step: question → choice → why → decision ID.

| Step | Question | Outcome |
|---|---|---|
| 1 | What does "done" mean? | Demo (A), with study tips (B) noted along the way → D1 |
| 2 | Fixed set of parts or any part? | Growing catalog; a part needs pictures + test frames to be labeled, + datasheet to be asked about → D2, D3 |
| 3 | What does a label promise? | Kind always; value/part number only when "obvious" (confident + steady ~1 s); "even we can't tell if too small" → D4 |
| 4 | One loop or two? | Two loops at the same time so the video never waits → D5 |
| 5 | How do loops share the scene? | Lock + snapshot. Bank's point: questions are about parts by name, often already off screen → tags + basic scene memory → D6 |
|  | Pausing | Bank: in real use you hold the camera on a part; pause is the stand-in → D7, later folded into D12 |
| 7 | Tag style | Asked what engineers use → checked (K-01) → reference designators + kind → D8 |
|  | Debugging | Bank: "anything that makes debug easier; make things small" → fakes for every part + JSON Lines log + separate scorer → D9, D10 |
| 6 | Replay clock | Bank: design for the real camera; YouTube is the special case → D11, D12 |
| 8 | What writes answers? | Bank chose a local model (b); 8 GB RAM noted → D13, D14. Then Q&A **parked** to focus on vision |
|  | Milestones | Reordered vision-first; test set (M2) before any model (M3) |
| 9 | How to score seeing? | Found / named right / missed / invented by IoU; flicker; speed → D15 |
| 10 | Which frames to label? | 15 random + 5 held per video; own labeling tool. Bank: one `value` field is enough (null = not readable) → D16 |
| 11 | Training data | Searched (K-02, K-03, K-04) → ElectroCom61; downloaded and checked (K-05, K-06, K-07) → D17, D18, D19 |
| 12 | Tracker | Three classes (Matcher, TagKeeper, LabelVoter) so a failure points to one class → D20 (confirmed) |
| 14 | Test videos | General purpose, three types tagged and scored separately; `other` for unknown parts → D22. 12 videos; Bank expects enough exist, so the YouTube count check (K-08) is skipped for now and done while picking videos in M2 → D23 |
| 15 | M1 in detail | 10 small tasks, each with a "done when"; no YouTube needed for M1; prediction P-03 written. Two questions left open (display, YouTube download method) |
| 13 | Outside code | Rule rewritten: well-known packages from pip/Homebrew allowed and pinned; code inside downloads, unneeded SDKs and others' pickles not allowed → D21 |

Leads from earlier chats (unverified, not used as facts): the Aevumed chat's five-layer
surgical-video pipeline and the suggestion that the temporal layer stands out; the
predictions-first style from the XOR / carry-chain projects.

## Session 2 (2026-11-25): planning continued
| Step | Question | Outcome |
|---|---|---|
| 1 | Where does the video show in M1? | Bank chose the browser page from the start, then WebSocket over MJPEG so chat can reuse the connection → D24 |
| 2 | How to get test videos? | Checked YouTube's Terms (K-08) → no downloading. Bank asked about playing YouTube in a page and reading frames: the page can't read the player's pixels (cross-site), screen capture is probably the same rules problem, and YouTube is test-only anyway → D25 |
| 3 | Repo layout | App code, tests, tools (outside Ada), experiments, catalog; `data/` kept out of git; Bank sets it up with plain mkdir commands on the Desktop → D26 |
| 4 | Choosing the detector | Checked licenses and pickle safety (K-09). Bank asked for the most common choice, like React for web → Ultralytics YOLO, with Ada released under AGPL-3.0; train on Mac first, Colab as fallback → D27, D28 |
| 5 | README structure | Skeleton README with 8 Parts mapped to milestones and the tables/figures each one must produce → D29 |
| 6 | Timeline | No deadline; session-sized tasks, a pick-up card, showable checkpoints → D30. Planning finished. |

## Session 3 (2026-11-25): first check run, M1 started
- Ran P-02: HELD. Group split planned (D31), new prediction P-04.
- M1 task 1 done: `.venv` created in the repo; installed and pinned OpenCV 5.1.0, NumPy 2.5.5,
  aiohttp 3.14.5 (`requirements.txt` from `pip freeze`); all three import.
- M1 task 2 done: `ada/records.py` (Box, Frame, Detection, Track, Scene; frozen records),
  10 tests pass on the Mac.
- M1 task 3 done: `ada/clock.py` (Clock interface, RealClock, FakeClock with pause), 17 tests pass.
- M1 task 4 done: `ada/video_source.py` (VideoSource interface, VideoFile with replay clock:
  frame for current time, drops counted, no look-ahead, frozen on pause, edits marked), 26 tests.
- M1 task 5 done: `ada/preprocessor.py` (resize to ≤ 640 wide, steadiness, sharpness), 31 tests.
- M1 task 6 done: `ada/detector.py` (Detector, FakeDetector with delay), `ada/tracker.py`
  (Tracker, FakeTracker, tag letters in one place), 35 tests.
- M1 task 7 drafted: `ada/overlay.py`, `ada/web_view.py` (aiohttp, one WebSocket, newest frame only),
  `ada/web/index.html`, temporary `ada/try_page.py`. Tested in the workspace end to end on a
  made-up 1280×720, 30 fps clip: page served, ~30 fps delivered, 0 dropped, pause froze the clock.
- First Mac run (iPhone clip `IMG_0338.MOV`): OpenCV opened it. Two runs: delivered 205 / dropped 56
  and 206 / 55, i.e. about **21% dropped with a fake detector that takes 0 ms**. The page showed
  "disconnected" because the video had already ended (and the old tab pointed at a stopped server).
  Fixes: video now waits for the page to connect; a page that connects late gets the current frame;
  the page reconnects by itself. 41 tests.
- Second Mac run with the fixes: the page showed the video with the three fake boxes and the scene
  list. Status at the end: t 4.4 s, 36.5 fps processed, 101 dropped (159 delivered).
- Pause/Play checked on the Mac: paused at t 3.0 s, video and time froze, button switched to Play.
  **M1 task 7 done.** Noticed: the status "fps" is frames shown ÷ total wall time, so it sinks
  while paused (showed 5.4). Fix in task 9: fps over the last second of playing time only.
- M1 task 8 drafted: `ada/event_log.py` (EventLog writing JSON Lines, thread safe; StageTimer;
  FakeEventLog; read_log). `try_page` now logs every frame with ms per stage (read, pre, detect,
  track, draw, encode, send) to `data/logs/` and prints the medians at the end. 46 tests.
  **Task 8 done** on the Mac; P-05 scored (HELD, preprocessing is 75% of each frame).
- M1 task 9 drafted: `ada/assistant.py` (owns all parts; `step()` handles one frame, `run()` the
  whole video; logs `frame`, `tracks`, `command`, `run_end`), `ada/scene_state.py` (latest scene
  under a lock), `ada/run.py` (command line, `--headless`, `--delay-ms`), `NullView`.
  Preprocessing time now split into resize / steady / sharp. Page fps now measured over the last
  30 frames, so it no longer sinks during a pause. `try_page.py` removed. 54 tests.
  Workspace check (synthetic 1080 × 1920, 60 fps): resize 6.5, steady 0.9, sharp 3.7 ms.
  **Task 9 done** on the Mac: 54 tests, page run fine, P-06 scored (HELD).
- M1 task 10 drafted: `tools/scorer.py` (speed report: processed fps over playing time, dropped
  share, latest frame lag, stage medians), `tools/make_clip30.py` (keeps every second frame).
  `run.py` no longer prints its own summary; the Assistant logs `video_start` and the clock time
  when it asks for each frame. 59 tests.
- Fixed while testing: lag was first measured *after* reading the frame, which added the read
  time (40.5 ms in a dry run); it now uses the time Ada asks (32.9 ms max, under one frame).
- **Task 10 done** on the Mac: 59 tests; P-03 MISSED, P-07 MISSED (both on drop share; the
  lag rule held). **M1 complete** (all 10 tasks).
- README Part 1 written (Figure 1 cropped from Bank's screenshot; Tables 1 and 2 from the pasted
  Mac outputs). `experiments/part1_skeleton/summarize.py` rebuilds both tables from the logs and
  saves `results.json`. **Checked on the Mac logs:** all numbers match; the one estimate in the
  README (processed fps "≈ 47") corrected to the measured 47.5.
- **Correction (K-10):** my guess that "the pipeline is too slow" was aimed at the wrong question.
  The clip is **60 fps**, not 30, so dropping frames is the live rules working as designed.
  Ada processed about 36 fps with the page open (≈ 27 ms per frame, inside the 33 ms budget for
  30 fps video) and about 47 fps without it (205 of 261 frames over 4.35 s).

## Session 4 (2026-11-25): M2 started
- M2 task list: (1) collect videos, (2) video list file, (3) frame picker, (4) labeling tool, (5) label.
- First source found (K-11): MIT OCW RES.3-002, 15 Arduino student-project videos, CC BY-NC-SA 4.0,
  MP4 downloads offered by MIT (hosted on archive.org). Bank downloaded all 15 to `data/videos/mit/`.
  Rule set: one course filmed the same way = one creator, so all MIT videos are **dev only**
  (D23, leakage); unused ones are spares and are never trained on.
- `experiments/part2_test_set/videos.csv` started (one row per video). `tools/skim_videos.py`
  prints each video's fps, length and size and writes a 12-frame contact sheet per video.
- Skimmed the 10 MIT videos that downloaded (all 640 × 360, 30 fps, "300k" low bitrate; several open
  with a card saying the quality is the best available). Most show people, not parts.
  **Picked for dev:** Short Project 3 (calculator, bench about 30 to 140 s) and Short Project 2
  (bench about 62 to 135 s). Spares: Short Project 1, Long Projects 1 and 2. Rejected: 5 others.
  Bench times are from the contact sheets; Bank to confirm by watching.
- D32: frame picking = 15 random inside the bench stretch + 5 held + 3 random outside ("no parts").
- M2 task 3 drafted: `tools/pick_frames.py` (seeded, frames ≥ 2 s apart, skips title cards,
  saves PNGs to `data/frames/<id>/` and starts `data/answer_keys/<id>.json`; never overwrites a key).
  66 tests.
- Ran the picker on `mit_sp3` (Mac): 18 frames, 15 inside + 3 outside, no held. 13 of 15 inside frames
  show the bench clearly; outside frames at 16.2 and 20.3 s show only people (good "no parts" tests);
  the outside frame at 142.6 s still shows the bench, because the stretch end (140 s, from the
  contact sheet) was early. Kept the set as picked (choosing again after seeing frames would look
  like picking); every frame is labeled by what is visible anyway.
- Seen in the frames: the round yellow and red parts look like push buttons with caps, not LEDs,
  although the description says LEDs. Led to D33 (labeling rules).

## Session 5 (2026-11-25 evening): `mit_sp2`
- Bank watched `mit_sp2` ("Back in Black Light Show"): the bench is on screen in three stretches,
  0:16 to 0:25, 1:00 to 1:08, 1:30 to 2:20 (my contact-sheet guess of 62 to 135 s missed the first one).
  `pick_frames.py` now accepts several stretches (`bench` column, e.g. `16-25;60-68;90-140`); 74 tests.
- The picker refused to run because `mit_sp2.json` already existed: it had been picked this morning
  with my wrong single stretch (62 to 135 s). Nothing was labeled in it yet, so it was deleted
  (key + frames) and picked again with Bank's stretches. Reason for redoing: the stretch definition
  was wrong (found by watching), not the difficulty of the frames.
- Fixed the ResourceWarning: it came from the test file opening the key without closing it.
- Re-picked `mit_sp2` (18 frames). Claude drafted labels (`experiments/part2_test_set/mit_sp2_draft.json`):
  small breadboard on the laptop (LEDs and buttons inside it as `ignore`), Arduino board (model not
  readable, so no value), breadboard with red/green/blue LEDs (LED rows as `ignore`); 3 frames with
  blur or a far camera fully `ignore`; 3 outside frames empty (people). D35 extended: drafts for dev
  videos only, locked videos labeled by Bank alone.
- Bank asked for individual LEDs. Added one box per LED (red, green, blue) on the right breadboard in
  the 6 clearest frames (19.7, 103.6, 110.7, 114.8, 123.1, 137.1 s), 10 to 13 LEDs each, read from
  6x zoomed crops; the lowest blurry rows stay `ignore`. LEDs are about 8 x 12 px, so IoU 0.5 is
  harsh for them: question for M3 (report small parts separately or use a looser threshold).
- Bank: the real app must not show clustered tags like this. Idea D36 noted in DESIGN.md open
  questions; to discuss later (before M4).
- **2026-12-11: `mit_sp2` answer key complete** (Bank confirmed 18/18). Both dev tutorial videos are labeled.
- Searched for more videos: NYU ITP physical computing tutorials (Vimeo; no license or download shown)
  and "Circuits I" lab videos on Manifold (download offered; no license or author shown). Bank decided
  not to email creators (D37), so ITP is out unless a license and download turn up.
- Bank looked at three Big Clive videos (exit sign, UVC lamp, LED wall light): sharp, close, well lit.
  Bank: tools should be labeled too, so D38 (tools as `tool:` kinds, scored separately).
- Moved `bigclive_20190203` (LED wall light) and `bigclive_20200609` (UVC lamps) into
  `data/videos/bigclive`; exit sign still downloading. Contact sheets: top-down bench view in all
  frames; mostly products (bulbs, lamp housing, driver box, LED strip) plus multimeter, clamp meter,
  power meter, pliers, magnifier; 20200609 has hand-drawn circuit diagrams at about 472 s and 535 s.
  Agreed D39 (how to label products and unlisted tools). `bigclive_20190203`: Bank watched; whole
  video is bench (the start and 3:55-4:27 show the product in packaging), so it gets no outside frames.
  Frames picked: seed 807814794, 15 in, 0 out, 0 held. Bank asked Claude to draft the labels, so the
  video moved from locked to dev (D35: drafts only on dev videos) and is excluded from study B.
  `bigclive_20200609` and the exit sign stay locked.
- Claude drafted `bigclive_20190203` (15 frames, 35 boxes): 29 `ignore` (products, LED strip,
  clamp meter, red test box), 4 pliers, 1 multimeter, 1 board/module (bare driver board at 741.78 s).
  Only 6 boxes are scored, and only 1 is a component: in this repair video almost everything on the
  bench is a whole product. It mainly tests tools and false alarms (Ada inventing parts on products).
- Bank checked all 15 frames (2026-12-11). Rule of thumb from Bank: unusual objects are not named;
  `ignore` box if Ada could mistake them for a part, otherwise no box (fits D39).
- `bigclive_20200609`: Bank chose the whole video as bench (0:00-12:35), so no outside frames from
  Big Clive. The "nothing here" test now rests on the 3 outside frames of each MIT video.
- Bank wanted tool frames. Instead of more random frames (re-rolling would be cherry-picking), used
  D32 held frames for the first time: Bank marked tool stretches 1:10-2:00, 3:13-3:52, 10:27-12:00;
  5 times drawn inside them with seed 20261211. First random pick (seed not recorded) discarded
  before any labeling and picked again.
- Bank asked Claude to draft `bigclive_20200609` too, so it moved to dev. Locked group now empty
  except the exit sign (`bigclive_20181108`, still downloading). Study B needs videos Bank labels alone.
- Claude drafted `bigclive_20200609` (20 frames, 66 boxes): 46 ignore, 8 capacitor, 7 board/module,
  3 multimeter, 2 test probe. Two diagram frames (471.84, 497.65) have no boxes. Bank checked all 20 (2026-12-11).
- `bigclive_20181108` (exit sign, 17:44) downloaded and skimmed: close-up boards with many parts; the
  hardest and most useful Big Clive video. Whole video as bench, no held frames. Bank asked Claude to
  draft it too, so it moved to dev. **Locked group is now empty**: study B needs new videos labeled by
  Bank alone, most likely Bank's own iPhone recordings (D37).
- Claude drafted `bigclive_20181108` (15 frames, 1920x1080, 167 boxes): 40 ignore, 30 capacitor,
  29 switch, 14 buzzer, 13 board/module, 13 battery, 13 LED, 11 inductor, 3 screwdriver, 1 multimeter.
  Transformer and choke labeled `inductor`. Parts under the clear film in the housing frames: ignore.
  Black round part near the board edge and tiny crystal/chip: ignore (unsure).
- Bank confirmed all 15 frames but said he cannot tell whether the part kinds are correct. So this key
  is really Claude's labels with Bank checking boxes and positions, not kinds. Scores on this video measure
  agreement with Claude's labeling, not checked truth. To strengthen: Bank learns to recognise the main
  kinds (see LEARNING) and rechecks the 4 board close-ups (840, 845, 927, 970 s).
- D40: Bank asked Claude to draft all answer keys from now on. Study B parked (no non-AI keys). Added L-32.
- Kind count from drafts: no resistors, chips, transistors, diodes yet. Downloaded 4 videos to fill the gap:
  `falcon_pushbutton`, `falcon_blink` (tutorial), `scanlime_008`, `scanlime_014` (kit). Contact sheets show
  resistors, 8-pin chip, Arduino ATmega, 2N7000 transistor, soldering iron. Stretches set from contact
  sheets (not watched): code/browser screens used as outside frames for the Falconphysics videos.
- Claude drafted `falcon_pushbutton` (18 frames, 1280x720 letterboxed, 95 boxes): first resistors (12) and
  chips (20: ATmega, FTDI, one small SOIC). Crystal labeled `other`; scissors `ignore` (D39); 3 code frames empty. Bank confirmed (2026-12-11).
- Claude drafted `falcon_blink` (18 frames, 1024x768, 52 boxes): mostly breadboard and Arduino; 6 resistors,
  2 LEDs, 9 chips. Two browser frames empty (a photo of a breadboard on a web page gets no box, like D39 diagrams).
- Claude drafted `scanlime_014` (15 frames, 640x360, 17 boxes): first transistor (2N7000), 5 resistors, a piezo
  disc as buzzer, pile of 1N400x diodes as ignore. 10 frames have no parts (screens, 3D prints, resin): heavily
  edited maker video, not a steady bench view; weakest video in the set.
- Claude drafted `scanlime_008` (16 frames, 640x360): kit PCB through the build, resistors, LEDs, transistor,
  LM331 chip, cutters, screwdriver; oscilloscope and USB meter `ignore`; 4 datasheet frames empty.
- 2026-12-11: Bank confirmed `falcon_blink`, `scanlime_014`, `scanlime_008`. Test set: 9 dev videos, 3 types
  (tutorial 4, repair 3, kit 2), all drafted by Claude (D40). Still thin: resistor ~12, chip ~6, transistor 2,
  diode 0 different parts. Next: decide more videos vs start M3.

## Checks

### K-01 What tag style do engineers use?
- **Why:** choosing tag style for D8.
- **What we did:** web search on reference designators.
- **Found:** a reference designator is usually one or two letters plus a number (R13, C1002)
  ([Wikipedia: Reference designator](https://en.wikipedia.org/wiki/Reference_designator)).
  IEEE 315 lists the class letters (R resistor, C capacitor, K relay; U inseparable assembly,
  A separable assembly). ASME Y14.44-2008 covers reference designations and was reaffirmed in
  2024 ([ASME page](https://asme.org/codes-standards/find-codes-standards/y14-44-reference-designations-electrical-electronics-parts-equipment)).
  Letters vary between systems (one uses N/D for analog/digital chips).
- **Not found:** any source on what engineers prefer *in a live video app*.
- **Led to:** D8, `U1 · chip` style.

### K-02 Which public datasets could train Ada?
- **Why:** M3 needs training data (Step 11).
- **What we did:** four web searches (general, ElectroCom61, Roboflow, Kaggle); opened the
  most promising pages.
- **Found (candidates):**
  - ElectroCom61: 2,121 images, 61 classes ([paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11847280),
    [Mendeley data](https://data.mendeley.com/datasets/6scy6h8sjz)).
  - Sem2L1 "Electronic components" on Roboflow: 16 kit-like classes, CC BY 4.0, image count unclear
    ([page](https://universe.roboflow.com/sem2l1/electronic-components-vfiqs-xreon)).
  - Roboflow-100 "circuit-elements": 45 classes, CC BY 4.0, likely PCBs; class list has
    duplicates like "Resistor" / "Resistort" / "Ressistor".
  - PCB Component Detection (Dataset Ninja): 1,410 images, 9 classes, CC0, recycling PCBs.
- **Led to:** D17 (check licenses and samples by hand; zip export only; `LabelMapper` for messy names).

### K-03 What is ElectroCom61 like?
- **What we did:** opened the Data in Brief article (2025, DOI 10.1016/j.dib.2025.111331).
- **Found:** three smartphone cameras; wooden desk, ceramic floor, dark desk backgrounds;
  several angles incl. close-ups; 6 to 12 components per photo; **no breadboards mentioned**.
  Authors' limits: 640×640 resize may distort and lose detail; capacitors vs resistors
  sometimes confused.
- **Led to:** P-01 (domain shift to bench video).

### K-04 What is ElectroCom61's license?
- **Found:** article is CC BY (covers the article). Our fetch of the Mendeley page found no
  dataset license. **Bank checked the page: MIT.** The download's `data.yaml` (Roboflow copy)
  says **CC BY 4.0**.
- **Led to:** D18: use it; credit the paper and both pages; note the difference in the repo.

### K-05 Is the download safe? (2026-11-23)
- **What we did:** moved `archive (2).zip` into `~/Downloads/untrusted/electrocom61/`, listed
  contents before unzipping, then counted file types.
- **Found:** 2121 `jpg`, 2123 `txt` (2121 labels + 2 READMEs), 1 `yaml`, 1 `csv`, 1 `zip`
  (the original). No code, no pickles.
- **Led to:** safe to read as plain text / images.

### K-06 How many examples per class?
- **What we did:** counted the first field of every label line (`awk`, no Python).
- **Found:** 61 classes, **10,817 boxes** (all splits together), 79 to 306 per class, median 170.
  Fewest: RFID-Scanner (79). Most: IC-Chip (306). Resistor 150, LED-Light 257, Arduino-Uno 153.
- **Shows:** classes are fairly balanced; none is starved.
- **Does not show:** per-split counts (train vs test), or box sizes.
- **Led to:** D19 (train on all 61). The narrow range means the "data vs accuracy" plot
  **[B]** won't show much from this dataset alone.

### K-07 What's in the CSV?
- **What we did:** read its first 5 lines.
- **Found:** columns `IMAGE_NAME, TYPE_OF_OBJECTS, OBJECT_NAME, BACKGROUND, DEVICE_NAME, DATA_TYPE`.
  The first four rows are **the same six parts photographed seconds apart**
  (11:36:20, :26, :39, 11:37:19), all on Wooden background, REDMI phone, Train.
- **Shows:** many images are near-duplicates of each other.
- **Led to:** P-02 (possible leakage between train and test).

### K-13 Our group split of ElectroCom61 (D31, M3 task 1, 2026-12-11)
- **What we did:** `experiments/part3_detector/make_split.py` (seed 20261211) on the download; reads only
  the CSV and file names. Twin rule as P-02; whole twin chains go to one split, aiming 70/20/10.
- **Pass rule (set before running):** 0 valid/test images with a twin in train.
- **Result: PASS.** 2,121 images → 1,774 placed in 716 groups (largest 25 photos). Train 1,503, valid 356,
  test 176 (of the placed images: 70.0 / 20.1 / 9.9 %). Unplaceable: 189 without timestamp and 72 others
  went to train; 86 were dropped for being within 60 s of a valid/test photo. 1,503 + 356 + 176 + 86 = 2,121.
- **Shows:** by our twin rule, nothing in valid/test has a near-copy in train (the official split had 42%).
- **Does not show:** the 189 photos without a timestamp could still be copies of test photos (can't be
  checked, so they stay in train, as D31 says); twins the 60 s rule misses (e.g. same parts photographed
  minutes apart) are not caught.
- **Led to:** M3 task 2 (class mapping) and task 4 (training); P-04 compares this test split with the official one.

### K-08 Can we download YouTube videos for testing? (2026-11-25)
- **Why:** M2 needs test video files.
- **What we did:** opened YouTube's Terms of Service ([link](https://www.youtube.com/static?template=terms)).
- **Found:** "Permissions and Restrictions" forbids accessing, reproducing, downloading or
  distributing content except as expressly authorized by the Service or with prior written
  permission from YouTube and rights holders; also forbids access by automated means.
- **Led to:** D25 (download-allowed sources or creator permission). Not legal advice.
- Note: the earlier "K-08" (counting YouTube videos) was never run; the video-count check
  now happens while collecting from download-allowed sources in M2.

### K-09 Detector licenses and weight-loading safety (2026-11-25)
- **Why:** choosing the detector (planning #4).
- **Found:**
  - Ultralytics YOLO: free license is AGPL-3.0; complying means publicly releasing the complete
    source of the whole derivative work, including scripts, configs and, where applicable, model
    weights; otherwise an Enterprise License is needed ([ultralytics.com/license](https://ultralytics.com/license)).
  - RF-DETR: detection sizes Nano, Small, Medium, Large are Apache 2.0; Atto, Femto, Pico, XL, 2XL
    use Roboflow's Platform Model License ([roboflow.com/model-licenses/rf-detr](https://roboflow.com/model-licenses/rf-detr)).
  - torchvision detectors (e.g. Faster R-CNN MobileNetV3 320 FPN): detection module is Beta.
    torchvision license believed BSD, not checked.
  - PyTorch: `torch.load(weights_only=True)` restricts unpickling to plain tensor state dicts and
    is the default since 2.6, but the docs still say never to load data from untrusted sources
    ([PyTorch serialization notes](https://docs.pytorch.org/docs/stable/notes/serialization.md)).
- **Led to:** D27 (Ultralytics YOLO, Ada under AGPL-3.0), D28.

### K-10 What is the test clip? (2026-11-25)
- **What we did:** read the clip's properties with OpenCV.
- **Found:** `IMG_0338.MOV` is 59.98 fps, 261 frames (4.35 s), 1080 × 1920 (portrait).
- **Shows:** drops in the first runs came from a 60 fps source, not a slow pipeline.
- **Raised:** (1) the 33 ms target assumes 30 fps video; 60 fps sources will always drop frames
  under live rules, which is correct behaviour, so scores should report processed fps, not drops
  alone. (2) The Preprocessor limits width only, so a portrait clip stays 640 × 1138; limiting the
  longer side may be better (decide in M5). (3) P-03 needs a 30 fps clip as written.

### K-11 Where can test videos come from? (2026-11-25)
- **Found:** MIT OpenCourseWare RES.3-002 (2017) lists 15 project videos, each with an MP4 download
  hosted on archive.org; license CC BY-NC-SA 4.0
  ([videos page](https://ocw.mit.edu/courses/res-3-002-collaborative-design-and-creative-expression-with-arduino-microcontrollers-january-iap-2017/resources/videos/)).
  Leiden University's "This is Arduino" lectures: no download option or video license stated.
  Arduino Starter Kit tutorials (2013, said to be CC): hosting not checked.
- **Led to:** MIT videos as the first dev source; locked videos must come from other creators.

### K-12 More video sources with license and download (2026-12-11)
- **What we did:** searched archive.org's catalogue for Arduino/breadboard/soldering videos with a
  Creative Commons license, skipping `youtube-*` items (third-party copies of YouTube videos), then
  opened the metadata of three candidates.
- **Found:**
  - **Big Clive** (teardowns and repairs of cheap electronics): about 900+ items `bigclive_YYYYMMDD`,
    e.g. "Inside Poundland's £2 bubble machine" (2019), CC BY-NC-ND 4.0, MP4 854×480 and WebM
    1920×1080 downloads. Uploaded by the account "BigCliveArchive"; the page links to Big Clive's
    site but does not say who runs the account (not confirmed to be him).
  - **Falconphysics** (Divine Child High School, 2010): "Setting up Push Button" (Arduino), CC BY-NC-SA
    3.0, MP4 1280×720, 6 min; also "Setting up Blink". Most of its 50 items are physics, not electronics.
  - **scanlime** (Micah Elizabeth Scott): 8 items, e.g. "Boldport #2 - Superhero" (an electronics kit),
    CC BY-ND 3.0, MOV 1920×1080, uploaded by her own address.
  - Other identifiers to check: HamNation, The Ben Heck Show, `arduino_uno`, `intro-ardu-nano`,
    `serial_buttons`, `diferencias-breadboards-grandes-800-puntos`.
- **Notes:** "ND" (no derivatives) licenses are fine for private testing, but annotated clips of
  those videos should not be published in the demo.
- **Led to:** candidate list for D23 (Big Clive = repair type; Falconphysics = tutorial; scanlime = kit).

## Predictions

### P-01 Domain shift (open; scored at M3)
- **Prediction:** a detector trained on ElectroCom61 scores clearly lower on our YouTube test
  frames than on ElectroCom61's own test split (no breadboards, no video blur in training data).
- **Pass rule:** "named right" on YouTube is at least 15 points below its own test split.
- **Result (2026-12-11): HELD.** Drawn frames checked (mit_sp3 44.51 s, bigclive_20181108 178.89 s,
  falcon_blink 22.31 s): key boxes sit on the parts, so the low score is not a coordinate bug. `scratch_n`, conf 0.25,
  640 px. Named right: ElectroCom61 test (our split, 176 photos, 889 parts) **69.1%** (found 76.8%,
  0.85 invented per photo); all 9 videos (170 frames, 557 parts) **2.2%** (found 2.3%, 0.38 invented per
  frame). Gap 66.9 points. By type: kit 8.6%, tutorial 2.3%, repair 0.0%. Best videos: falcon_blink 13.5%,
  scanlime_008 12.5%; 0% on both MIT videos and all three Big Clive videos. Per kind: breadboard 9.7%,
  board/module 3.6%, every other kind 0%. (First run without falcon_blink: 1.0% on 152 frames.)
- **Shows:** the detector learned ElectroCom61's photos, not parts in general. On video it draws few boxes,
  and the ones it draws are large and loose (one box over most of the exit sign; a breadboard box that
  covers only part of the breadboard); on mit_sp3 it draws none. Small parts are never boxed.
- **Does not show:** why. Next checks: P-09 (confidence) and P-10 (image size).

### P-02 Group leakage (open; checked before M3, no training needed)
- **Prediction:** photo groups (same parts, taken within ~1 min) are split across Train and Test,
  so ElectroCom61's official test split leaks.
- **Pass rule:** > 20% of Test images have a photo from the same group in Train.
- **If it holds:** make our own split by group (whole groups go to train **or** test).
- **Method (fixed before running):** `experiments/p02_leakage.py`. Two photos are **twins** if
  they have the same set of part types (counts ignored), same background, same phone, and were
  taken ≤ 60 s apart (time from the file name). Splits read two ways: from the downloaded
  train/valid/test folders (the split we'd train with) and from the CSV's `DATA_TYPE`.
  Script tested on a made-up 6-row dataset first (got the expected 1 of 2).
- **Result (2026-11-25): HELD.**

  *Table P-02. Test images with a twin in Train (twin = same part types, background, phone, ≤ 60 s apart).*
  | Split read from | Train | Valid | Test | Test with a twin in Train |
  |---|---|---|---|---|
  | Downloaded folders (the split we'd train with) | 1,237 | 412 | 185 | **78 / 185 = 42.2%** |
  | CSV `DATA_TYPE` | 1,321 | 376 | 185 | **132 / 185 = 71.4%** |

  Coverage: CSV has 2,071 rows (1,882 with a timestamp in the name, 189 without); 1,834 matched
  one folder image, 48 matched images in more than one split ("ambiguous"), 0 not found.
  The download has 2,121 images, so about 50 images have no CSV row.
- **Shows:** ElectroCom61's test split leaks. In the split we'd train with, 42% of test images
  have a near-duplicate in training, so its official test score will be too high.
  The folder split and the CSV split differ (the Roboflow export was re-split).
- **Does not show:** how much the score is inflated (needs training, P-04); whether the 60 s
  rule is the right cut-off (not varied); anything about the 237 images left out (189 without
  timestamp + 48 ambiguous). The 48 ambiguous ones (same second, different splits) look like
  more duplicates but were not counted.
- **Led to:** D31 (our own group split) and P-04.

### P-03 Replay clock drops frames like live (open; scored at end of M1)
- **Prediction:** with a 30 fps clip and a FakeDetector that waits 50 ms, Ada handles
  ~20 frames/s (1 s ÷ 50 ms), so ~1/3 of frames are dropped.
- **Pass rule:** dropped share between 25% and 40%, and no frame shown later than its
  time + one frame.
- **How "shown later" is measured (fixed before the Mac run):** for each frame, the clock time
  at the moment Ada asks for the newest frame minus that frame's own time (scorer: "latest frame
  lag"); it must stay under one frame (33.3 ms at 30 fps).
- **Warning before the Mac run:** a workspace dry run (synthetic clip, same settings) dropped
  55%. The prediction counted only the 50 ms detector delay and ignored the ~20 ms the other
  stages take (P-05), so it will probably miss. It stays as written; see P-07.
- **Result (2026-11-25, Mac, `clip30.avi` = every second frame of `IMG_0338.MOV`, 131 frames at
  29.99 fps, `--headless --delay-ms 50`): MISSED.** Dropped **61.1%** (80 of 131), outside 25 to 40%.
  Latest frame lag 32.8 ms max, under 33.3 ms, so the lag half of the rule held.

  *Table P-03. Speed report.*
  | processed fps | dropped | lag max | read | pre | detect | other | total |
  |---|---|---|---|---|---|---|---|
  | 11.5 | 61.1% | 32.8 ms | 14.59 | 15.03 | 55.04 | 2.92 | 87.60 |

- **Why it missed:** the frame cost 87.6 ms, not 50. The prediction ignored every stage except
  the fake delay. 1000 / 87.6 = 11.4 fps handled, matching the 11.5 measured, so the drop share
  follows the per-frame cost exactly.
- **Shows:** the replay clock behaves like live, which is what P-03 was really testing: Ada never
  got a frame older than one frame (lag ≤ 32.8 ms), and slowness turned into dropped frames,
  not into falling behind.
- **Does not show:** behaviour with a real detector or a real camera.

### P-07 Drops with the full cost per frame (open; scored with P-03)
- **Prediction:** with the 30 fps clip and `--delay-ms 50`, each frame costs about
  50 + 20.5 (other stages, P-05) = 70.5 ms, so Ada handles about 1000 / 70.5 = 14.2 fps of 30,
  and about 53% of frames are dropped.
- **Pass rule:** dropped share between 45% and 60%, and latest frame lag under 33.3 ms.
- **Honesty note:** written after seeing the workspace dry run (55%), so it is not a blind
  prediction; the arithmetic uses only the Mac numbers from P-05.
- **Result (same run as P-03): MISSED.** Dropped 61.1%, just outside 45 to 60%; lag 32.8 ms held.
- **Why it missed:** two costs I didn't expect:
  - `read` was **14.6 ms** here vs 2.1 ms in P-05. The 30 fps copy is MJPG in .avi, which the Mac
    decodes in software, and each read also grabs the skipped frames; the iPhone's HEVC file is
    decoded by the Mac's video hardware. So the test clip's format changed the cost.
  - `detect` was **55.0 ms** for a 50 ms sleep: the operating system wakes the program ~5 ms late.
- **Raised:** (1) test clips should keep a hardware-decoded format (H.264/HEVC), or the read cost
  will distort speed results; (2) a sleep is not an exact delay, so fake delays should be
  reported as measured, not as set.

### P-08 How good is YOLO11n from scratch on ElectroCom61? (open; scored after M3 task 4)
- **Why:** D41 chose from scratch (no pretrained weights). We need to know if that is good enough.
- **Prediction (a guess, not from a source):** after 150 epochs, mAP50 over the 61 classes on our
  group-split **valid** set is at least 0.50.
- **Pass rule:** mAP50 (valid, best epoch) ≥ 0.50 → HELD; below → MISSED. If MISSED, revisit D41
  (pretrained weights) with this number as the reason.
- **Result (2026-12-11): HELD.** `runs/scratch_n`, 150 epochs in 5.47 h on the M1. Best weights on valid
  (356 images, 2,118 boxes): **mAP50 0.685**, mAP50-95 0.436, precision 0.635, recall 0.666.
  Inference 1.7 ms per image (plus 15.3 ms postprocess).
- **Shows:** from scratch is good enough on ElectroCom61-style photos to keep D41 for now.
- **Does not show:** anything about bench video (that is P-01); valid also picked the best epoch, so it is
  slightly optimistic (the 176-image test split is the honest number, not yet run). Classes with very few
  valid boxes (ESP32 1, GSM 1, IC-Base-14 2, Trimmer-Pot 3, Motion 3) give unreliable scores.
- **Raised:** the kinds our videos need most are among the weakest classes: Resistor 0.44, IC-Chip 0.57,
  BJT 0.37, MOSFET 0.39, IGBT 0.49, Zener 0.15, Capacitor-10mf 0.34, Fuse 0.34 (precision 1, recall 0).
  Some may be confusions between look-alike classes that map to the same kind (e.g. three transistor
  classes), which our kind-level scoring would forgive. Also: P-04 as written needs a second model trained
  on the official split, because our train list contains photos from the official test folder.

### P-09 Does Ada see parts in video but with low confidence? (open)
- **Prediction (a guess):** lowering the confidence cut-off from 0.25 to 0.05 raises "found" on the videos
  from 1.2% to at least 10%.
- **Pass rule:** found ≥ 10% at conf 0.05 → HELD (she sees parts but is unsure); below → MISSED.
- **Result (2026-12-11): MISSED.** Found on videos 2.3% → **4.5%** (named right 3.1%), while invented boxes
  rose from 0.38 to 3.58 per frame. ElectroCom61 test: found 76.8% → 94.4%.
- **Shows:** low confidence is not the main reason; the extra low-confidence boxes on video are mostly wrong.

### P-10 Are the parts too small at 640 px? (open)
- **Prediction (a guess):** running at 1280 px (conf 0.25) raises "found" on the videos to at least 10%.
- **Pass rule:** found ≥ 10% at 1280 px → HELD (size is a main cause); below → MISSED.
- **Result (2026-12-11): MISSED.** Found on videos 2.3% → **1.1%**; ElectroCom61 test also fell
  (named right 69.1% → 49.6%), as expected for a model trained at 640 px.
- **Shows:** simply enlarging the picture does not help. **Does not show:** that size plays no part
  (a model trained at a larger size, or on smaller parts, was not tried).

### K-14 Is the official yolo11n.pt safe to convert? (2026-12-11, in a separate workspace)
- **What we did:** downloaded `yolo11n.pt` from Ultralytics' GitHub release v8.3.0 into a separate folder;
  listed its pickle imports with `pickletools` (reads the file as data, runs nothing); loaded it with
  `torch.load(weights_only=True)` allowing only those classes (torch 2.15.0, Ultralytics 8.4.234).
- **Found:** SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`, 5,613,764 bytes.
  29 imports, all torch layers or Ultralytics model blocks, plus OrderedDict and set; no os, subprocess,
  eval, exec or getattr. Loads with weights_only=True: 499 tensors, 2,639,825 numbers. Into our 61-class
  model, 493 of 499 tensors transfer (the 6 that differ are the class-naming head).
- **Does not show:** that the numbers are what Ultralytics trained (only that the file cannot run code).
- **Led to:** D42, `tools/safe_weights.py` (+ a test that a pickle asking for os.system is refused).

### P-11 Do pretrained weights carry over to bench video? (open; overnight run `pre_n`)
- **Why:** P-01 showed from scratch reaches only 2.2% named right on our videos.
- **Prediction (a guess):** the same training (150 epochs, batch 8, 640 px, same split) started from
  pretrained weights gets at least **20%** named right on our 9 videos (conf 0.25).
- **Pass rule:** ≥ 20% → HELD; below → MISSED. Also reported: valid mAP50 and our ElectroCom61 test,
  to compare with `scratch_n` (0.685, 69.1%).
- **Training result (2026-12-12):** `pre_n`, 150 epochs in 5.06 h. Valid mAP50 **0.915** (scratch_n 0.685),
  mAP50-95 0.602 (0.436), P 0.910, R 0.899. Resistor 0.44 → 0.89, IC-Chip 0.57 → 0.95, BJT 0.37 → 0.83,
  MOSFET 0.39 → 0.89, Zener 0.15 → 0.74, Fuse 0.34 → 0.96.
- **Result (2026-12-12): MISSED.** Named right on our 9 videos **5.0%** (scratch_n 2.2%), found 6.3%,
  0.53 invented per frame. ElectroCom61 test 92.1% (69.1%). Best: falcon_blink 26.9%, scanlime_008 12.5%,
  falcon_pushbutton 11.8%; still 0% on both MIT and all three Big Clive videos.
- **Shows:** pretrained helps only the large things: breadboard 9.7% → 17.2%, board/module 3.6% → 14.3%.
  Every small kind is still **0%** (LED 114, switch 98, capacitor 54, resistor 30, chip 30 parts).
- **Raised:** parts may simply be much smaller in our frames than in ElectroCom61 photos (P-12).

### P-12 Are parts much smaller in our videos than in ElectroCom61? (open; no training)
- **Why:** P-11: pretrained finds big things on video (breadboard, boards) but 0% of every small kind.
- **Prediction (a guess):** (a) the median part box in our 9 videos is at least **5x smaller** (area share
  of the picture) than in our ElectroCom61 test photos; (b) with `pre_n`, named right on video parts that
  are medium or large (>= 1% of the picture) is at least 15 points higher than on tiny/small ones.
- **Pass rule:** both (a) and (b) → HELD; otherwise MISSED (say which part failed).
- **Buckets:** tiny < 0.1%, small 0.1-1%, medium 1-10%, large >= 10% of the picture area.
- **Result (2026-12-12): MISSED, on part (b).** (a) held: median part 3.43% of the picture in ElectroCom61,
  0.46% in our videos, **7.5x larger**. (b) missed: on video, medium+large named right 28/213 = 13.1% vs
  tiny+small 0/344 = 0%, a gap of 13.1 points (rule: 15).
  | size | ElectroCom61 parts | named right | video parts | named right |
  |---|---|---|---|---|
  | tiny | 2 | 0.0% | 143 | 0.0% |
  | small | 156 | 81.4% | 201 | 0.0% |
  | medium | 597 | 94.8% | 139 | **0.0%** |
  | large | 134 | 94.0% | 74 | 37.8% |
- **Shows:** parts in our videos are much smaller, but size is not the whole story: at the **same size**
  (medium, 1-10%) Ada gets 94.8% on ElectroCom61 and 0% on video. Only large things work on video.
- **Does not show:** what else differs (picture quality, clutter, parts inside breadboards, angle); the kinds
  in each bucket also differ between sources.

### K-15 Looking at pre_n's mistakes on video (2026-12-12; 4 drawn frames, qualitative only)
- **Frames:** bigclive_20181108 840.40, falcon_pushbutton 144.59, scanlime_008 1125.02, mit_sp3 30.63
  (the last has only an `ignore` box, so nothing to learn from it).
- **Seen:**
  1. Ada boxes only big structures, and badly: the exit-sign PCB called "breadboard" (0.54) with a box
     spilling over the paper; the Arduino split at the rubber band into a left box (0.72) and two
     overlapping right boxes (0.46, 0.34). Small and medium parts get no box at all, even clear ones
     (electrolytic capacitors, yellow transformer, battery pack, resistor in fingers).
  2. Even the most ElectroCom-like scene (scanlime 1125: loose parts on a wooden desk) fails: the TO-92
     transistor is called "capacitor" (0.42); the green and the clear 5 mm LED get no box.
  3. Duplicate boxes on one object (likely two ElectroCom classes mapped to the same kind, e.g. two
     Arduino classes, which class-wise NMS keeps both of): counts as invented.
  4. A printed drawing of an exit sign is boxed as "other" (0.30): a picture taken for a part.
- **Raised (not measured):** many parts in our videos are **varieties ElectroCom61 may not show**: a NiMH
  pack (vs AA/9 V cells), a wound transformer (vs small inductors), DIP switches (vs push/rocker/tact),
  SMD LEDs on strips, an Arduino Duemilanove. Next: look at ElectroCom61 training photos for our kinds.

### K-16 What ElectroCom61 teaches, next to our videos (2026-12-12; 12 training photos, qualitative)
- **Seen:** every photo is taken from straight above, in bright even light, on a plain surface (wood,
  marble, grey); parts lie loose and apart; nothing is plugged in, soldered or held. Examples per class:
  LED-Light = a single small white LED lying on the table; Push-Switch and Tact-Switch = small loose
  black switches; Inductor = a small black coil with two legs; 1.5 V battery = AA cells; Breadboard =
  an almost empty half-size breadboard. The same photo often appears for several classes (many parts each).
- **Compared with our videos:** our parts are mostly **in use**: LEDs and buttons plugged into breadboards
  (often in rows), parts soldered on boards, held in fingers, seen at an angle in mixed light. Several of
  our kinds are varieties not shown here: DIP switches, a wound transformer, a NiMH pack, SMD LED strips,
  full-size crowded breadboards.
- **Suggests (not measured):** the main gap is *what the training photos show*, loose parts from above,
  not picture size or quality alone. This fits K-15 (the loose transistor on a desk was the only
  ElectroCom-like scene, and still lost, so quality may also play a part).

### K-17 Search for bench-like training data (2026-12-12; licenses as stated on the pages, not checked further)
- **AI Breadboard** (Roboflow, lsa-vtrbd/ai-breadboard-nwdst): CC BY 4.0, 266 images; resistor, capacitor,
  diode, Breadboard, IC, led (+ Line_area); breadboards with parts plugged in.
- **Resistor Detection** (Roboflow, circuits-project/resistor-detection-5azes): CC BY 4.0, 756 images;
  resistor, wire, breadboard; made for photos of real breadboard circuits.
- **PCB Object Detection** (Hugging Face, Arshia82sbn): MIT, 1,788 train + 173 valid, 21 classes incl.
  transformer, battery, buzzer, switch, relay, fuse; **origin of the photos not stated** (points to a
  Roboflow project), so the license chain is unclear.
- Many others are tiny, have no license shown, or are empty (e.g. lsa-vtrbd/breadboard-unified: 0 images).
- **Looked (2026-12-12):** AI Breadboard: a real lab breadboard from above, parts plugged in, labels are
  polygons, extra class Line_area (wires). Resistor Detection: mostly one long breadboard from an angle with
  a few resistors and jumper wires plugged in (`rgb_*.png`), plus some phone-video frames of loose
  resistors; "wire" = jumpers and resistor legs. Both in context, both repetitive (few boards).

### P-13 Do in-circuit training photos help on bench video? (open; overnight run `kinds_mix`)
- **Setup:** pretrained (D42), trained on our kinds (D44) with ElectroCom61 (our split) + AI Breadboard (266,
  CC BY 4.0) + Resistor Detection (756, CC BY 4.0), both forked to Bank's Roboflow workspace and exported
  as YOLOv8 v1 on 2026-12-12. Same settings as pre_n (150 epochs, batch 8, 640 px, seed 0).
- **Prediction (a guess):** named right on our 9 videos (conf 0.25) at least **10%** (pre_n 5.0%), and
  resistors on video at least **20%** of 30 (pre_n 0%).
- **Pass rule:** both → HELD; otherwise MISSED (say which).
- **Data check (2026-12-12):** first build silently dropped polygon labels (AI Breadboard 748, Resistor
  Detection 713). Fixed: polygons become their enclosing box; dropped-by-class and unreadable now counted apart.
- **Caution:** this run changes two things at once (kinds instead of 61 classes, and more data). If it helps,
  a second run on ElectroCom61 alone, trained on kinds, separates the two.
- **Training (2026-12-12):** `kinds_mix` stopped at **141 of 150 epochs** ("141 epochs completed in 9.145 h",
  including a lid-closed pause; why it stopped early is not known yet). Valid (ElectroCom61, 17 kinds) mAP50
  **0.931**, mAP50-95 0.577; resistor 0.871, chip 0.906, switch 0.872, buzzer 0.811 (recall 0.447).
  Not comparable to pre_n's 0.915 (61 classes, stricter).
- **Result (2026-12-12): MISSED on both parts.** Named right on our 9 videos **7.7%** (rule 10%; pre_n 5.0%,
  scratch_n 2.2%); resistors **16.7%** (5 of 30; rule 20%; pre_n 0%). Found 9.0%; invented rose to 1.02 per
  frame (pre_n 0.53), 44 of them resistors. ElectroCom61 test 90.6% (pre_n 92.1%).
  By video: falcon_blink 32.7%, scanlime_008 25.0%, falcon_pushbutton 20.4%; MIT and Big Clive still 0%.
  By kind: breadboard 21.5%, board/module 21.4%, resistor 16.7%; LED, switch, capacitor, chip still 0%.
  By size: small parts 2.5% (was 0%), large 51.4% (was 37.8%), medium still 0%.
- **Shows:** in-circuit photos help a little, mostly for the kinds they contain (resistor, breadboard), and
  the first small parts are now found. Not enough: most kinds and the wide MIT/Big Clive shots stay at 0%.
- **Does not show:** whether kinds-training or the extra data caused the gain (both changed).

### P-14 Does a larger inference size help the kinds_mix model? (open; no training)
- **Why:** P-10 (1280 px) hurt the from-scratch model, but kinds_mix now finds some small parts, and parts in
  our videos are 7.5x smaller than in ElectroCom61 (P-12).
- **Prediction (a guess):** scoring kinds_mix at 1280 px raises named right on our 9 videos from 7.7% to at
  least **10%**.
- **Pass rule:** ≥ 10% → HELD; below → MISSED.
- **Result (2026-12-12): MISSED.** At 1280 px named right on videos fell to **4.5%** (640 px: 7.7%), invented
  rose to 1.26 per frame; ElectroCom61 test fell to 81.9% (90.6%). Medium video parts 0% → 3.6%, large 51.4%
  → 21.6%. **Shows:** a model trained at 640 px is not helped by a bigger input; size has to be learned, not
  zoomed.

### K-18 First live run with the real detector (2026-12-12, falcon_blink, kinds_mix, M1 MPS)
- **Speed report:** video 14.90 fps (67.1 ms per frame); processed 296 frames in 21.19 s = 14.0 fps; dropped
  20 (6.3%); latest frame lag 66.3 ms max (limit 67.1). Median ms: read 1.26, pre 10.19 (resize 9.03,
  steady 0.11, sharp 0.99), **detect 42.86**, track 0.01, draw 0.14, encode 0.75, send 0.03, **total 55.27**.
- **Shows:** Ada keeps up with this 15 fps video, but at 55 ms per frame she could not keep up with a 30 fps
  video (33.4 ms budget). Detection is 78% of the time; resize (9 ms) is the next largest.
- **Seen:** on the opening browser screen she boxed the web page text as "breadboard" (75%, 55%).
- **Correction:** this video was first noted as 30 fps; it is 14.9 fps.
- **Raised (M5):** where do the 43 ms of `detect` go (Ultralytics pre/post-processing vs the network)?

### P-15 Where do the 43 ms of detection go? (2026-12-12; MISSED)
- **Prediction:** the network ("inference") under 10 ms; most of the rest is pre/post-processing.
- **Result: MISSED.** kinds_mix, MPS, 60 frames of falcon_blink (from 120 s, resized to 640 wide; first 5
  skipped): median preprocess 0.8 ms, **inference 39.9 ms**, postprocess 0.3 ms, whole call 41.3 ms.
- **Shows:** the network itself is the cost. The 2.4-2.8 ms "inference" in training reports was per image in
  batches during validation, not one frame at a time.
- **Caution:** MPS is asynchronous; the split between steps may not be exact (the whole-call time is).
- **Raised (M5):** CPU vs MPS for single frames; Core ML export (Apple Neural Engine); smaller input size.

### P-16 Is the CPU faster than the M1 GPU for one frame? (2026-12-12; MISSED, and P-15 corrected)
- **Prediction:** CPU under 40 ms, faster than the GPU for single frames.
- **Result: MISSED.** Same 60 frames: CPU 41.9 ms, **MPS 12.6 ms** (whole predict call, median).
- **Found:** Ultralytics' `select_device` uses MPS only when asked by name and otherwise the CPU (checked in
  its code, 8.4.234). So **P-15 measured the CPU**, and so did Ada in K-18 (YoloDetector passed no device).
- **Fix:** YoloDetector now defaults to MPS when available; `ada.run --device` to choose; device logged.
- **Caution:** MPS is asynchronous; part of the cost may appear when boxes are read. Ada's own speed report
  is the real check.

### K-19 Ada on the M1 GPU (2026-12-12, falcon_blink full video, headless, kinds_mix, device mps)
- **Speed report:** processed 3,471 frames in 236.03 s = 14.7 fps; dropped 47 (1.3%); latest frame lag 34.1 ms
  max. Median ms: read 1.29, pre 13.67 (**resize 12.40**, steady 0.13, sharp 1.10), **detect 20.76**, track
  0.01, draw 0.15, encode 0.87, send 0.01, **total 36.65**.
- **Compared with K-18 (CPU):** detect 42.86 → 20.76 ms, total 55.27 → 36.65 ms, dropped 6.3% → 1.3%, max lag
  66.3 → 34.1 ms. (K-18 covered only the first 21 s with the browser page; this run is the whole video,
  headless, so the comparison is approximate.)
- **Shows:** the GPU halves detection inside Ada, but less than the 12.6 ms predict-only test (the boxes still
  have to be read back from the GPU). Total is still above the 33.4 ms budget of a 30 fps video.
- **Raised (M5):** resize is now a third of the time (12.4 ms for one 1024x768 frame is unexpectedly slow).

### P-17 Did kinds-training or the extra photos cause the P-13 gain? (open; overnight run `kinds_ec`)
- **Setup:** as kinds_mix (pretrained, 17 kinds, 150 epochs, batch 8, 640 px, seed 0), but ElectroCom61 only
  (`data/kinds_ec`).
- **Prediction (a guess):** most of the gain came from the extra photos: kinds_ec names at most **6.0%** right on
  our 9 videos (pre_n 5.0%, kinds_mix 7.7%) and at most **1 of 30** resistors (kinds_mix 5).
- **Pass rule:** both → HELD; otherwise MISSED (say which).
- **Status (2026-12-13): optional overnight filler.** First attempt crashed (disk full). Bank: not needed now;
  run it only when the Mac would otherwise be idle.
- **Caution:** one seed per run; 2.7 points on 557 parts is about 15 parts, so small differences may be noise.
- **Result (2026-12-15):** invented per frame 1.05 → **0.67** (down 36%, rule needed 40%); named right 8.0% →
  **6.5%** (rule needed ≥ 7.0%). **MISSED on both.** Training stopped early at epoch 144, best at epoch 44;
  ElectroCom61 valid mAP50 0.924 (kinds_mix 0.931); our ElectroCom61 test 92.2%. falcon_pushbutton invented
  2.17 per frame, still the worst video. Per-video and per-kind comparison: `tools/compare_scores.py`.
- **Per kind (compare_scores):** invented "resistors" 44 → **1**, "other" 15 → 3; breadboard 51 → 42 and
  board/module 39 → 46 barely moved (90 → 88). Named right fell mainly in falcon_pushbutton (20.4% → 10.8%,
  about 9 of 93 parts) and scanlime_008 (25.0% → 12.5%, 3 of 24); it rose in all three bigclive videos.
- **What it shows:** fewer invented boxes, but less than predicted, and named right fell. One seed per model, so
  a 1.5 point change in named right (8 of 538 parts) may be noise.

### P-18 Why does resizing take 12 ms inside Ada? (2026-12-13)
- **Prediction:** (a) alone, INTER_AREA 1024x768 → 640x480 takes ≤ 3 ms on the M1; (b) interleaved with the
  detector it is clearly slower (≥ 9 ms). Suspected cause: OpenCV and PyTorch threads competing.
- **Result:** (a) **HELD** (2.9 ms; INTER_LINEAR 0.2 ms). (b) **HELD** (14.5 ms; INTER_LINEAR still 0.2 ms).
  **Suspected cause wrong:** with 1 OpenCV thread, INTER_AREA still 14.4 ms. Why AREA slows next to the model:
  not known.
- **Fix:** Preprocessor resizes with INTER_LINEAR, which Ultralytics itself uses when loading training images
  (`data/base.py`) and in prediction (`LetterBox`, `data/augment.py`), checked in 8.4.234.
- **Ada's speed report after the fix (falcon_blink, headless, mps):** 3,465 frames, 14.7 fps, dropped 53 (1.5%),
  max lag 36.6 ms. Median ms: read 1.47, pre 4.37 (**resize 0.56**, steady 0.28, **sharp 3.09**), detect 22.12,
  track 0.01, draw 0.24, encode 1.62, send 0.02, **total 29.81** (K-19: 36.65; 30 fps budget 33.4).
- **Noticed:** sharpness rose 1.10 → 3.09 ms and encode 0.87 → 1.62 ms. Possibly the same unexplained slowdown
  now hitting the next CPU step after detection; not measured. Headroom under 33.4 ms is only ~3.6 ms, and this
  was a 15 fps video: a 30 fps video is the real test.

### P-19 Does the real tracker make tags steady? (open; M4)
- **Measure:** `tools/track_stats.py` on Ada's run log: jumps (tag's box moves to IoU < 0.3 between consecutive
  frames), blinks (tag gone and back within 1 s), new tags; per minute of video.
- **Before:** FakeTracker, falcon_blink, kinds_mix, `run_20261213_084415.jsonl` (to be measured).
- **Prediction (a guess):** the D45 tracker cuts **jumps and blinks per minute by at least 80% each** on the
  same video and model.
- **Pass rule:** both cuts ≥ 80% → HELD; otherwise MISSED (say which).
- **Caution:** held parts (D45) are drawn at their last place, so they cannot blink by construction; blinks after
  the 1 s hold still count. New tags per minute will be reported: with the never-reuse rule it can rise.
- **Result (2026-12-13): HELD on paper, but the test was weak.** Same video and model, IouTracker: jumps
  239 → **0**, blinks 360 → **0** (both cut 100%). **New tags 13 → 208** (3.3 → 52.9 per min).
- **Why weak (mistake, logged):** the D45 tracker cannot fail either measure. A tag only continues on a box with
  IoU ≥ 0.3, so it can never "jump" to IoU < 0.3; a missed tag is held for 1 s and never comes back after
  that, so it can never "blink". The flicker did not go away: it moved into **new tags** (a part lost for more
  than 1 s, or seen as another kind, comes back under a new number). The prediction should have been about a
  measure the tracker could fail.
- **Speed in this run:** total 34.43 ms (detect 25.74), dropped 3.3%, max lag 66.9 ms; the morning run had 29.81
  (detect 22.12). The tracker itself costs 0.05 ms, so the difference is run-to-run variation in detection.
- **Where the 208 tags came from (same log):** lifetime median 1.24 s; 118 lived 0.5-1.5 s (seen once or twice,
  then the 1 s hold), 59 lived 1.5-5 s, 28 lived 5-30 s, 2 over 30 s. By kind: breadboard 78, board/module 62,
  resistor 31, other 17, motor 9, capacitor 9, battery 2. Longest: X73 breadboard 41.9 s, X2 breadboard 30.5 s.
  Led to D47.

### P-20 Do confirming and merging (D47) cut new tags without hiding parts? (open)
- **Before:** P-19 run (`run_20261213_090008.jsonl`): 52.9 new tags per min; parts shown per frame: to be measured
  with the updated `track_stats` on that log.
- **Prediction (a guess):** with D47, new tags per minute **≤ 10**, and parts shown per frame **at least half**
  of before.
- **Pass rule:** both → HELD; otherwise MISSED (say which). Either can fail: the tracker cannot make tags steady
  and keep everything on screen at the same time by construction.
- **Result (2026-12-13): MISSED on the first part.** New tags 208 → **89** (52.9 → **22.6 per min**; rule ≤ 10).
  Shown per frame 3.01 → **2.09** (69% of before; rule ≥ 50%: held). Log `run_20261213_090940.jsonl`.
- **Shows:** D47 removes more than half the extra tags while keeping most parts on screen, but tags still
  change about every 3 seconds.

### K-20 What the new tags really are (2026-12-13; `tools/tag_births.py` on run_20261213_090940, 40 births looked at)
- **Small kinds (16 births: resistor, other, capacitor, motor):** about **13 are not parts at all**: a **thumb or
  fingertip called "capacitor" 4 times** (78.1, 84.4, 95.8, 176.5 s); breadboard holes called "motor" (22.0 s) or
  "resistor" (35.2 s); jumper wires called "other" (48.2 s); a web page called "resistor" (8.1 s); pieces of the
  Arduino called "other"/"motor" (66.4, 131.2, 161.3, 165.2, 165.7 s). **Real:** R4, a resistor being plugged in
  (187.9 s); R5 (188.4 s) is a second, larger box round the same resistor.
- **Big kinds (24 births):** the Arduino and breadboard are boxed **in pieces** that change from frame to frame
  (left part, right part, a thin strip, the whole board), partly because the board is larger than the frame and
  held in the hands. Pieces overlap each other side by side, so D47's "70% inside" merge rarely applies. Pieces of
  the Arduino are also called "breadboard" (75.3, 77.2, 80.7 s).
- **Not seen:** a steady box simply flipping kind (the guess for D48). The guess was wrong.
- **Shows:** most remaining tag churn is the detector (false parts that last 3+ frames, fragmented big boxes),
  not the tracker's rules. Hands are a new false-alarm source: ElectroCom61 photos have few hands.

### P-21 Are the false parts mostly low-confidence? (2026-12-13; MISSED)
- **Prediction:** at conf 0.5 (vs 0.25), invented per frame on our videos falls by ≥ 50% and named right by ≤ 2 points.
- **Result (kinds_mix):**
  | conf | EC61 named right | EC61 invented/frame | videos named right | videos found | videos invented/frame | resistors (invented) |
  |---|---|---|---|---|---|---|
  | 0.25 | 90.6% | 0.45 | 8.0% | 9.3% | 1.05 | 16.7% (44) |
  | 0.4 | 84.8% | 0.23 | 7.8% | 8.6% | 0.76 | 16.7% (39) |
  | 0.5 | 77.8% | 0.12 | 6.9% | 7.8% | 0.59 | 10.0% (36) |
  | 0.6 | 66.8% | 0.09 | 6.1% | 6.5% | 0.42 | 6.7% (31) |
  At 0.5 invented fell **44%** (rule 50%: missed); named right fell 1.1 points (rule ≤ 2: held). **MISSED.**
- **Shows:** on ElectroCom61 photos the false boxes are low-confidence (0.25 → 0.5 removes 73% of them); on video
  they are not (44%): Ada is **confidently wrong** on bench video, another sign of the gap between the two.
- **Raised:** 0.4 costs almost nothing on video (named right 8.0 → 7.8%) and removes 28% of false boxes.

### P-22 Does absorbing pieces (D50) cut new tags? (open)
- **Setup:** falcon_blink, kinds_mix, **conf 0.25** (as in P-20, so only D50 changes). Before: P-20, 22.6 new tags
  per min, 2.09 shown per frame. Also run falcon_pushbutton (not tuned on) and report.
- **Prediction (a guess):** on falcon_blink new tags **≤ 10 per min** and shown **≥ 1.5 per frame**.
- **Pass rule:** both → HELD; otherwise MISSED.
- **Result (2026-12-13): MISSED.** falcon_blink (`run_20261213_154544`): new tags 22.6 → **18.1 per min** (rule ≤ 10),
  shown **1.99** per frame (rule ≥ 1.5: held). Jumps 0 → 12.5 per min: D50 lets a part continue on a nested box
  of a different size, so a size change now counts as a "jump" (by design, not a wrong part). Processed 3,138
  frames (P-20: 3,463), so more frames were dropped. Speed report: detect **37.53 ms** (usually ~22), total 50.79,
  dropped 10.8%. Likely cause: Mac on battery (checked 2026-12-14: on battery; not confirmed for that run). Tag
  counts are not affected by speed, but fewer processed frames can change them a little.
  **Rule from now on: speed runs only on AC power** (battery can slow the GPU).
  falcon_pushbutton (`run_20261213_154952`, not tuned on, no earlier baseline): 34.4 new tags per min, 6.17 shown
  per frame, jumps 2.0 per min.
- **Shows:** tracker rules have reached diminishing returns (52.9 → 22.6 → 18.1 per min on falcon_blink); K-20
  shows the rest is the detector (false parts lasting 3+ frames, boxes in pieces). Crowded scenes
  (pushbutton) churn more.

### P-23 Does the grouped display (D46) clear the clutter? (open)
- **Measure:** `tools/overlay_compare.py` redraws every frame of a run log with both overlays (only the display
  differs): labels per frame, share of the picture covered by label backgrounds, overlapping label pairs per frame.
- **Data:** falcon_pushbutton log `run_20261213_154952.jsonl` (6.17 parts shown per frame; not tuned on).
- **Prediction (a guess):** grouped vs full: covered share **at least 50% lower**, overlapping pairs **at least
  80% lower**.
- **Pass rule:** both → HELD; otherwise MISSED.
- **Result (2026-12-14): HELD.** 4,169 frames, 640x360. Full: 6.17 labels, **3.82%** covered, **2.45** overlapping
  pairs per frame. Grouped: 3.28 labels, **1.26%** covered (−67%), **0.11** overlapping pairs (−96%).
- **Does not show:** that the display reads better on a crowded *bench*. The 6 busiest frames picked by
  `overlay_compare` (207-334 s) are all the **code screen** at the end of falcon_pushbutton, where Ada sees 16-25
  "resistors" in highlighted words of Arduino code. Grouping shortens those to "R x9", "R x3", but the frames
  should have no parts at all. Picture opened in Chrome (Preview gave NSFileProviderInternalErrorDomain error 12,
  probably iCloud-synced Desktop with full iCloud storage).

### K-21 Screens full of text are Ada's biggest false-alarm source (2026-12-14; from the P-23 picture)
- On falcon_pushbutton's code screen recording (from ~215 s), Ada shows 16-25 parts per frame, almost all
  "resistor" boxes on highlighted words, plus "breadboard" boxes on the editor. This is why that run averaged 6.17
  parts per frame, and fits the web page called "breadboard" in falcon_blink (K-18) and the 3.28 invented per frame
  on falcon_pushbutton (P-13).
- **Raised:** training needs negative examples (screens, text, hands) with no parts, alongside the labeling plan.
  `overlay_compare` should pick its busiest frames inside bench stretches only.

### K-22 Sources for extra training frames (2026-12-14; archive.org pages, licenses as stated)
- archive.org lists 179 Falconphysics items; electronics among them: **Electronics 1, Resistor Color Codes** and
  **Electronics 2, Variable Resistors** (both **CC BY-NC-ND 2.0**), **Ohm's Law** (CC BY-NC-ND 3.0; a PhET simulator
  on screen, 11:27), **Processing Interface** (**CC BY-NC-SA 3.0**; a code editor on screen, 4:45). The rest are
  physics demos, school web tools and lectures.
- **Open question:** whether training a model on "no derivatives" (ND) videos is allowed is a legal question we
  cannot settle; so far ND videos are used for private testing only.
- **Not yet checked:** other archive.org leads from K-12 (arduino_uno, intro-ardu-nano, serial_buttons, HamNation,
  Ben Heck).

### K-31 Box smoothing in the live view (written 2026-12-19 before trying it)
- **Where it came from:** Bank ran Ada with commons_s epoch 15: "the boxes aren't that smooth". The tracker copied
  each raw detection box every frame, so the detector's few-pixel wobble showed as shaking.
- **Change:** `IouTracker(alpha)` moves a shown box only alpha of the way to the new detection; `ada.run --smooth`
  (default 0.4; 1.0 = old behaviour). Display only: detections and scores are unchanged.
- **Guess:** boxes look calm at 0.4 without visibly lagging when the camera moves. Judged by Bank's eye on a
  non-test video (the bench test clips are not used for tuning).

### K-46 134 pictures we already chose were never labeled (2026-12-25)
- `split.csv` of the three Commons rounds lists 134 still pictures in the train split that are not in `checked.txt`, after
  leaving out every author of the Commons test split and of the bench test. Many look right by title (breadboard, LED,
  resistor and amplifier builds). They have not all been looked at.
- **Fetching them here failed.** The tool now names the project page and asks for compressed answers, as the Wikimedia robot
  policy wants, and waits 30 seconds between pictures. The site still refused some with that policy as the reason, so it
  was stopped after 5 pictures. The files of rounds 1 to 3 should still be in `data/commons*` on the Mac.
- **Led to:** labeling these is the best supported next step for goal 1, since correct labels gave the largest gain (P-52).

### K-45 The training labels were wrong, the answer key was not (2026-12-24, all 152 Commons pictures looked at)
- **How it was found:** while P-38 trained, the labels were drawn on the pictures. In round 3, `c0018.jpg` had three resistor
  boxes on empty breadboard next to the real resistors.
- **Counts for small parts (not boards, breadboards or hidden areas).** "No usable label" means that no old box of that
  kind overlapped the corrected box by IoU 0.5 or more.

  | round | pictures | small parts, old labels | corrected | parts with no usable old label | old boxes that were wrong |
  |---|---|---|---|---|---|
  | 1 (commons) | 84 | 237 | 394 | **202 (51%)** | 45 |
  | 2 (commons2) | 32 | 242 | 242 | 19 (8%) | 20 |
  | 3 (commons3) | 36 | 227 | 229 | **76 (33%)** | 74 |

  Round 1 mostly lacks labels (chips, capacitors, resistors, LEDs on boards); round 3 has boxes beside the part.
- **The bench test key:** three frames from three clips (b02, b04, b06) were drawn; their boxes sit on the parts. The key
  was not changed, so all earlier bench scores stand.
- **Why it matters:** a part without a label is background to the model, so it learns not to report it. That fits K-42 (4):
  the misses are parts not found, not parts named wrong. Every model since commons_s learned from round 1. P-38 and P-49,
  running now, use the old labels of all three rounds.
- **Corrected by** Claude from the pictures, redrawn and looked at again for 18 of the 38 sheets (one box needed a second fix). Not checked by Bank yet.
  Files: `experiments/label_fixes_2026-12-24/labels.json`; `tools/apply_label_fixes.py` writes them on the Mac and keeps
  the old ones.

### K-44 Why the first P-38 try on Kaggle failed (2026-12-24, read from the Kaggle log)
- Version 13 of the notebook (2026-12-20) stopped after 61 seconds: the command named `data_cloud/kinds_commons2.yaml`, but
  the uploaded dataset (version 8, 1.09 GB) holds only `kinds_commons3`. Nothing was trained. The check line above it did
  look for kinds_commons3; only the training line was not updated.
- commons2_s's own log settles its settings: one T4, batch 16, 640 px, AdamW chosen automatically (lr 0.000476), 6,000
  train pictures, 25 epochs in 2.18 hours. P-38 uses the same.

### K-43 The baseline gives the same score on another machine (2026-12-24)
- commons_s epoch 15, numbers only, loaded with weights_only=True on a cloud CPU and scored with `tools/score_folder.py`
  (the scorer's own matching): **148 of 667, 22.2%**, invented 0.55 per frame, precision 81.8%, and the same count on all
  six clips as K-30. Scores from the Mac and from this machine can be compared.
- P-38's packed zip was also checked: 6,190 train pictures, repeat 5 for both new rounds (160 and 180 copies), as noted.
  It holds the 84 re-checked round 1 pictures (420 copies). No zip of the original commons_s data was found, so K-42 (2)
  stays unsettled.
- Wikimedia refused picture downloads from this machine (HTTP 429, too many requests), so no new pictures were fetched.

### K-42 Reading the records before P-38 (2026-12-22; saved score files recomputed, nothing run)
1. **P-36 is closed.** HANDOFF still listed it as open; it was scored on 2026-12-18 (12.6%, MISSED).
2. **commons_s probably did not train on the 84 pictures K-30 and P-37 name.** P-33 records 103 first pass pictures for
   commons_s. The 84 re-checked ones are the later P-34 build, which only YOLOE (P-36) and commons2_s are recorded as
   using. To be settled by `tools/check_p38.py` (counts inside the packed zips). The scores do not change; "84 checked
   pictures tripled the score" would become "103 first pass pictures", with their known label gaps.
3. **The baseline had one try, the challengers six** (P-46).
4. **The misses on the bench test are parts not found, not parts named wrong.** commons_s epoch 15: 158 of 667 found,
   and 148 of those 158 (94%) named right. Resistors: 6 of 194 found. Parts under 0.1% of the picture: 2 of 208 named
   right. Together resistors and LEDs are more than half of the key (348 of 667); LEDs reach 71 of 154.
5. **An answer time baseline partly exists.** Mean writing time for qwen3.5:4b was 3.7 to 5.6 s (P-39 to P-41) and
   10.2 s for wiring questions (P-45). Not measured: the full wait from question to answer, the time to the first word, and
   whether the Mac was on AC power (P-40 left a 1.5 s difference unexplained).
- **Tools:** `tools/check_p38.py` (reads only), `score_checkpoints.py --bench-test` (all checkpoints, one column per
  clip), and `score_detections` now saves bench test counts per frame, so two models can be compared frame by frame.

### K-41 Upload and remove test videos from the page (2026-12-20)
- **Where it came from:** Bank, 2026-12-20: "add upload videos, so we can more video to play with, as well as delete some
  videos".
- **Change:** the Test videos list in the source menu ends with Upload videos (several at once; dropping files on the
  video works too). Files are streamed into the first video folder (`data/videos` unless `--videos` says otherwise),
  never replace a file (a second copy becomes "name 2"), and only .mov .mp4 .m4v .avi .mkv up to 4 GB are taken. Each
  video row has a bin icon on hover; it asks "Remove name?" in the menu, then moves the file to `data/videos/removed/`
  (not deleted, so a mistake can be undone; empty that folder by hand). The video playing now cannot be removed.
- **Follow up (Bank, same day):** the list is called Videos; each video row has ··· that opens a small menu with
  Delete (no confirm row inside the list). Delete still moves the file to `data/videos/removed/`. Then (Delete alone
  looked odd): the menu shows the video's length, size and picture size, and has Play from start, Rename (in the
  list; the extension stays, an existing name is refused, a playing video keeps playing), Show in Finder, Delete.
  Tests 210 pass. Then (Bank: "everything is just too bold and weird"): both menus made quiet like a native menu:
  13 px type, 28 px rows, no icons, no shadow, thin line, light grey labels; rename edits the name in place.
- **Bug (Bank: "show cameras doesnt work"):** when Chrome refused the camera, the reason was written and then wiped by
  the camera list refresh, so the click seemed to do nothing. Now the reason stays (blocked: how to allow it in the
  address bar; busy; none found), and the menu opens at once instead of waiting for the camera list. Checked in Chrome
  with permission refused and with it allowed.
- **Safety:** any website open in the browser can reach 127.0.0.1, so the page connection and the upload now refuse
  requests from another site (Origin check; uploads also need a header only Ada's page sends). Checked: a request
  claiming another site got 403.
- **Checks:** unit tests (free name, remove moves the file, playing or unlisted video refused), 204 pass. In Chrome on
  Linux: upload a file named "My bench (1).mp4" (stored as "My bench 1.mp4"), remove it with the confirm row; no
  script errors. Uploads, like the videos already there, stay local (`data/` is not in git).

### K-40 Pick the source on the page: test videos, the Mac's camera, the iPhone (2026-12-20, D61)
- **Where it came from:** Bank, 2026-12-20: the iPhone did not show up (`--list-cameras` found only camera 0), and
  "in the interface, we should be able to select: sets of test video, laptop's own camera, iphone's camera or anything
  that can be connect to laptop".
- **Why the browser captures the camera:** OpenCV run from Terminal warns about `AVCaptureDeviceTypeContinuityCamera`
  and Info.plist and lists only the built in camera, so `--camera N` cannot reach the iPhone. Chrome lists Continuity
  Camera (a report of the same iPhone camera working in Chrome on a Mac: forum.obsidian.md, "macOS Continuity Camera is
  detected by getUserMedia but delivers zero video frames in Obsidian").
- **Change:** a source button in the controls (key S) opens our own menu with two groups: Cameras (from the browser,
  by name) and Test videos (files directly in `data/videos`, or folders given with `--videos`). A page camera sends
  JPEGs (at most about 15 a second, one in flight, none while paused) over the page connection to `BrowserCamera`,
  which keeps only the newest in memory. Picking a source forgets the old scene, like Play again. Ada only opens a
  video that is on the list. `python -m ada.run --weights ... --rag` with no video now starts with no source and waits
  for a pick; a video or `--camera N` still works as before. A reloaded page picks the same camera up again.
- **Checks:** unit tests (video list, newest picture only, dropped count, pause, bad picture, refused path, switching
  detaches the camera, scene forgotten), 201 pass. In Chrome on Linux with Chrome's fake camera: no source screen,
  menu, camera on, reload picks it up again, switch to a test video; no script errors. Not yet tried with a real
  iPhone.
- **Follow up (Bank, same day):** no "Choose a video or a camera" button; with nothing on, the source menu opens by
  itself (once; closed stays closed).
- **For K-39:** the two stutter runs can use the iPhone from the menu; the rule there then applies to page cameras too.

### K-39 Does the background look make the live video stutter? (written 2026-12-20, before the runs)
- **Where it came from:** first live run (Bank, 2026-12-20): "everytime a new box appear, it lag". A laptop keyboard
  was taken for a board (tag A6, so several boards had appeared), and each new board or chip started a look with
  qwen3.5:4b, which shares the M1's GPU and 8 GB with the detector.
- **Changes:** a background look now waits until a part has been tracked for 3 s (one-off boxes never trigger one);
  `ada.run --no-prelook` turns the background look off (a question still looks when asked). The speed report now
  prints the slowest frames (p95, max) and the number of stutters (frames over twice the median time), because the
  median hides them.
- **Runs:** the same live scene twice, about 60 s each, moving the camera the same way: A with the background look,
  B with `--no-prelook`. Then `python -m tools.scorer` on each log.
- **Prediction (a guess):** B has at most half of A's stutters, and a lower max frame time.
- **Rule:** if B holds, the camera runs look only when asked by default (`--camera` implies `--no-prelook`); if not,
  the lag is from something else (the detector on new parts, smoothing), and that is looked at next.

### K-38 Live camera (2026-12-20, D60)
- **Change:** `ada.run --camera N` runs Ada on a live camera instead of a file; `ada.run --list-cameras` shows which
  numbers give a picture (on a Mac an iPhone with Continuity Camera is another number). A reader thread keeps only the
  newest picture and counts the rest as dropped; pause freezes the picture; 50 failed reads in a row end the run.
  Nothing is saved.
- **Checks:** unit tests with a fake camera (newest picture, dropped count, pause, release, lost camera). Not yet run
  on a real camera. Live runs are not scored (no key); the bench test (22% named right for commons_s) is the best
  guess of how the detector does on a real bench.

### K-37 Part numbers on the video (2026-12-20)
- **Why:** the number keys and /2 pick parts by number, but the numbers were only in the parts strip, so matching "3"
  to a box meant reading tags on the video. From the 2026-12-19 brainstorm, idea 1.
- **Change:** the server keeps the numbers (`ada/part_numbers.py`, the page's old rule: a part keeps its number while
  tracked, a new part takes the smallest free one, Play again starts over) and sends them with the scene; the page
  uses them. The overlay draws each number as a small white badge at the box's top-right corner: inside a big box,
  just outside a small one (under 4 badges wide or tall), so it never covers a small part or the colored tag.
- **Checks:** unit tests for the numbering rule, the badge, and the numbers in the scene message. Rendered on a frame
  with hand-placed boxes to check placement (not detections).

### K-36 Questions after the video ends saw every part as gone (found live 2026-12-19)
- **What happened:** live on clip 0022, the first "what does A1 do?" got the Uno answer. After the video ended, the
  same question got "A1 looks like a board, last seen at 20 s" and the generic module note, with A1 still in the
  last frame. Questions were stamped with the clock, which runs on after the end (and during a pause), so every part
  was more than 1 s "old"; that also skipped the look, so the Uno name was lost.
- **Fix:** a question gets the video time of the frame on screen. A name the look already found is kept even when the
  part has left the screen (no new look without a picture). A unit test asks a question 30 s after the end; it fails
  on the old code and passes now.

### P-45 Do wiring questions get every connection when they are allowed a few more lines? (written 2026-12-19, before the run)
- **Where it came from:** P-44: "how do I wire a 16x2 LCD?" found the right note but the answer stopped after power and
  contrast, because the prompt asks for one or two short sentences.
- **Set (written and committed before the change):** `catalog/rag_questions_wiring.json`, 9 wiring questions (LCD,
  I2C LCD, HC-SR04, relay, button, servo, potentiometer, LED, DHT11), sha256 starts f3cd2cdc82ce0152. Each lists two
  or three connections that must all appear.
- **Change:** a question with wire, wiring, connect, hook up or pinout in it is a wiring question. It gets one extra
  instruction ("list every connection the passages give, which pin goes where, in up to five short lines, citing the
  passages") and 220 tokens instead of 120. Every other question gets exactly the old prompt. In set 1 and the hard
  set this applies to "how do I wire a 16x2 LCD?" and "how are the holes of a breadboard connected?".
- **Runs:** qwen3.5:4b on the wiring set (once), set 1 and the hard set.
- **Prediction (a guess):** wiring set at least 7/9 right, at most 1 wrong; set 1 plus hard set at least 42/43 right
  with 0 wrong (the LCD question should now be right); the two wiring questions in the old sets may take longer, the
  rest keep their time.
- **Pass rule:** HELD if all hold. If the longer answers get refused by the checker (more numbers to back up), that is
  reported, not fixed on these sets.
- **Result (2026-12-19, Bank's M1, `data/rag_eval/p45_*.json`):** HELD.
  - Wiring set: **9/9 right**, 0 wrong (guess: at least 7/9); retrieval hit@1 8/9, hit@3 9/9. Mean 10.2 s, max 20.0 s.
  - Old sets: set 1 25/25, hard 17/18 with **0 wrong** and 1 refused → 42/43 right (rule: at least 42, 0 wrong).
    Times for the other questions stayed put (set 1 mean 5.3 s).
  - The refused one is again the LCD question, and the checker was right to refuse it: the longer answer said "D4 to
    D7 (pins 9–12)" (they are pins 11 to 14) and sent R/W to the microcontroller (it goes to ground). The note's
    "7 to 14 D0 to D7" made the model count the pins itself, and it counted wrong. The user would have seen "I'm not
    sure" instead of a wrong pin.
- **What it means:** with room for every connection, wiring answers name the pins people need, and the old questions
  are unchanged. Two costs: wiring answers take about twice as long (10 s, up to 20 s), and a longer answer gives the
  model more chances to work something out wrongly; the checker caught the one case here. A note that lists each pin
  number on its own (11 D4, 12 D5, ...) would leave nothing to count, a change for a later set.

### K-35 Look in the background, and notes for six more common parts (written 2026-12-19, before the run)
- **Background look:** when a board or chip is first tracked (detector at least 0.5 sure), Ada starts the look at
  once on its own thread, so the name is usually ready before anyone asks. A question about a part whose look is
  still running waits for that look (up to 30 s) instead of asking again. Play again bumps a generation number, so a
  look that started before it cannot store a name under a reused tag. Unit tests cover the wait, the restart and
  which tracks are looked at.
- **New notes** (each fact checked against the sources listed in `catalog/notes/README.md` before writing):
  board.md gets "16x2 LCD", "I2C LCD backpack", "Ultrasonic sensor (HC-SR04)", "Temperature and humidity sensor
  (DHT11)" and "Relay modules"; a new other.md has "Voltage regulator (7805)". 27 chunks become 33.
- **Tuning set change:** "how do I wire a 16x2 LCD?" in the hard set was a question the notes could not answer
  (right meant "I'm not sure"). The notes now answer it, so its expected source becomes board.md#16x2 LCD with the
  facts RS and D4.

### P-44 Do the new notes answer questions about them, without hurting the old ones? (written 2026-12-19, before the run)
- **Set:** `catalog/rag_questions_notes2.json`, 12 questions written and locked before any answer (sha256 starts
  d01e26e17ba53604): 10 the new notes answer, 2 they do not (BMP280 address, A4988 current limit).
- **Runs:** qwen3.5:4b on the new set (once), and on set 1 and the hard set as a regression check (6 more chunks
  compete in retrieval now).
- **Prediction (a guess):** new set at least 10/12 right and at most 1 wrong; retrieval hit@3 at least 9/10; set 1
  plus hard set at least 42/43 right and 0 wrong.
- **Pass rule:** HELD if all three hold. If the old sets lose right answers, retrieval is checked first (did a new
  chunk push out the right one?) before any note is changed.
- **Result (2026-12-19, Bank's M1, `data/rag_eval/p44_*.json`):** MISSED on one clause.
  - New set: **12/12 right**, 0 wrong (guess: at least 10/12); retrieval hit@1 and hit@3 10/10.
  - Old sets: set 1 25/25, hard 17/18 → 42/43 right but **1 wrong** (rule: 0 wrong). Retrieval did not suffer:
    set 1 21/22 and 22/22, hard 15/15 and 15/15. The six new chunks pushed nothing out.
  - The wrong one is the question this patch changed, "how do I wire a 16x2 LCD?". The right section came first, and
    the answer was true but stopped halfway: "Wire the 16 pins of the HD44780 controller according to its pinout [1],
    using VSS for ground and VDD for 5V power, then connect V0 to a 10k potentiometer set between 5V and ground to
    adjust contrast [1]." Power and contrast only; nothing about RS, E or D4 to D7, so nobody could wire it from that.
- **What it means:** the notes now hold the answer, but the prompt's "one or two short sentences" is too short for a
  wiring question, which needs several steps. A fix (letting how-to-wire questions use a few more sentences, or a
  short list) is a new change, judged on questions written for it, not on this set.

### K-33 Natural answers: no percentages, one opening line, the exact part's own note (written 2026-12-19, before the check)
- **Where it came from:** Bank, after the first live answer with the look ("A1 looks like a board (91% sure) at the
  bottom middle. It looks like an Arduino Uno. It runs the uploaded program using an ATmega328P microcontroller [2]."):
  "i dont think we need %. make it more natural". The answer also used the chip note, not the Uno note.
- **Change:** the opening line has no percentage: "D1 looks like an LED, at the top left." when the detector is
  fairly sure (0.5 or more), "R3 might be a resistor, ..." when it is not. When the look names the part, that name
  replaces the kind in the same line ("A1 looks like an Arduino Uno, at the bottom middle.") instead of a second
  sentence. The part line sent to the model says "fairly sure" or "not sure" instead of a number. The prompt now asks
  the model to answer from the exact part's own passage with one or two facts that help at the bench, written plainly.
- **Check:** the prompt changed, so set 1 and the hard set are rerun as a regression check (they are tuning sets, not
  a test; the locked P-41 set is not rerun). Guess: still at least 42 of 43 right and 0 wrong. If it drops, the prompt
  addition is taken back.
- **Result (2026-12-19, Bank's M1):** set 1 25/25, hard 16/18 → **41/43, 1 wrong, 1 refused** → MISSED; the
  prompt addition is taken back. Mean writing time 6.9 s and 6.3 s (P-40: 5.4 and 5.1). "Give one or two facts
  that help" made the model say more: it answered "how do I wire a 16x2 LCD?" (not in the notes) instead of "I'm not
  sure", and added a number to the blue LED answer that the checker refused. Live, the first answer with the look
  was right: "A1 looks like an Arduino Uno, at the bottom middle. It runs your uploaded program using an ATmega328P
  microcontroller [2]. It can be powered over USB or from 7 to 12 V on the barrel jack [1]."
- **Kept:** the opening line without percentages and "fairly sure" / "not sure" in the part line (rules, covered by
  unit tests; the eval sets never see them).

### K-34 Use the named part's note, said only when the look names it (written 2026-12-19, before the check)
- **Change:** the K-33 sentence is gone from the prompt. Instead, when the look names a part, the part line itself
  ends with "so answer from the Arduino Uno passage first". Questions without a look get exactly the P-40 prompt.
- **Check:** the eval sets have no look, so their prompts are byte for byte the P-40 ones; a rerun would only measure
  the model's day to day noise, and is skipped. The check is live: "what does A1 do?" on clip 0022 should cite the
  Arduino Uno passage. Source names on the page are now capitalised the same way (Board, Chip, LED).
- **Result (2026-12-19, live on clip 0022):** "A1 looks like an Arduino Uno, at the bottom middle. A1 runs the
  uploaded program using an ATmega328P microcontroller [2]. It has 14 digital input/output pins and 6 analog inputs
  [1]." with [1] Board: Arduino Uno → held: the Uno passage is cited and its facts are used. One live answer, so this
  shows the hint works, not how often.

### P-43 With places for look-alikes, does the look stop calling other boards "Arduino Uno"? (written 2026-12-19, before the run)
- **Where it came from:** P-42 named every Uno right (44/44) but also called 7 of 50 other boards "Arduino Uno"
  (3 Duemilanove, a Mega, a motor driver, a Raspberry Pi, part of a board). The list had no place for them.
- **Change:** the board list is now Arduino Uno, Arduino Nano, Arduino Mega, another Arduino board, ESP32 board,
  Raspberry Pi, "sensor, display or driver module", "shield or other board", or "can't tell". The prompt explains
  "another Arduino board" (Duemilanove, Leonardo, Micro, Pro Mini), says to pick Arduino Uno only if UNO is printed
  on it or the model is sure, and that a wrong name is worse than no name. "Another Arduino board", the module and the
  shield choices give no name. Chips: the prompt says to name a chip only if the name can be read.
- **Run:** `tools.look_test` with commons_s epoch 15 on Commons rounds 2 and 3 train pictures only (P-42 stopped in
  round 1, so none of these crops was seen), at most 150 crops. Blind as before: the sheets are labeled by Claude, who commits
  the truth list before reading looks.csv.
- **Prediction (a guess):** Unos named "Arduino Uno" at least 75% (some will drop to "can't tell" with the stricter
  prompt); other boards named "Arduino Uno" at most 10%; mean look time at most 8 s.
- **Pass rule:** the same as P-42. If both name rates hold, the look goes back on by default; otherwise it stays off.
- **Not blind (2026-12-19):** looks.csv arrived in the same message as the sheets, so the names were seen while
  judging. To limit that, only crops whose board is clear from the picture alone are counted: 5 with UNO readable,
  14 Uno-shaped with the model unreadable (left out), 4 other Arduinos (2 Duemilanove, a Leonardo, a Diecimila-like),
  and 109 crops that are not Uno-shaped at all (modules, perfboards, LCDs, shields, parts of boards). 18 chips.
- **Result (scored in `experiments/p43_look/`):** by the pass rule as written → HELD.
  - Unos named "Arduino Uno": **5/5** (P-42: 44/44). Other boards named "Arduino Uno": **0 of 113** (P-42: 7 of 50).
    The look-alikes went where the new list sent them: the Leonardo and a Duemilanove were answered as themselves
    (off the list, so no name), others as "another Arduino board" or "can't tell".
  - Of the 14 Uno-shaped boards: 7 "Arduino Uno", 4 "Arduino Nano", 3 no name.
  - Look time: mean 3.7 s, max 6.1 s (guess: at most 8 s).
- **What the rule did not cover:** the other names are wrong most of the time. "Arduino Nano" was right 1 time in 8
  (four Uno-shaped boards, a Duemilanove and a Mega-like board were called Nano), "ESP32 board" 0 in 4 (two ESP8266
  modules, a purple board, an XBee adapter) and "555 timer" 0 in 2 (both 28-pin chips). Saying those would put a
  wrong sentence at the top of an answer.
- **Change after the result:** only "Arduino Uno" and "ATmega328P" (14 right in P-42, none judged wrong) are names
  Ada says. The other choices stay on the list, so look-alikes have somewhere to go, but choosing them gives no name.
  This only removes names, so it cannot add a wrong one. With that, the look is on by default again; `ada.run --rag
  --no-look` turns it off. Only 5 clear Unos were in this run, so the Uno rate rests mostly on P-42's 44.

### P-42 Does a look at the picture name boards and chips correctly? (written 2026-12-19, before the run)
- **Where it came from:** in the live view "what does A1 do?" got the generic module note for an Arduino Uno. The
  detector knows only kinds, and "board/module" covers an Uno and a sonar module alike.
- **Change:** `ada/identifier.py`. For a tagged board/module or chip that is on screen, Ada crops the part from the
  newest frame (10% margin, at most 512 px) and asks qwen3.5:4b, the same model that writes answers, to pick one name
  from a short list: Arduino Uno, Arduino Nano, Arduino Mega, ESP32 board, sensor or display module (boards); 555
  timer, ATmega328P, another chip (chips); or "can't tell". Anything off the list counts as no name. The name is
  asked once per tag, added to the answer ("It looks like an Arduino Uno."), and used for the search. `ada.run
  --rag` looks by default; `--no-look` turns it off.
- **Run:** `tools.look_test` with commons_s epoch 15 on the Commons train pictures (rounds 1 to 3, never test
  pictures), at most 150 crops. The contact sheets show only numbers and kinds. Claude judges what each crop really
  is from the sheets first, blind, writes that list here, and only then reads the names in looks.csv.
- **Prediction (a guess):** of the crops judged to be an Arduino Uno, at least 75% named "Arduino Uno"; of the crops
  judged not to be an Uno, at most 10% named "Arduino Uno"; mean look time at most 8 s after the first.
- **Pass rule:** the look stays on by default if both name rates hold. If more than 10% of the non-Uno crops are
  named "Arduino Uno", wrong names are worse than none, and the look goes off by default. Chips are reported but do
  not decide (few expected).
- **Blind truth (2026-12-19, written before reading looks.csv):** `experiments/p42_look/truth.csv` (sha256 starts
  cdebeb5c5b7ea6cb), judged from the 5 sheets. 114 boards: 44 clearly an Uno, 20 Uno-shaped with the model unreadable
  (left out of both rates), 4 Duemilanove, 1 Mega, 1 Nano-like, 1 ESP32, 29 other modules or boards, 14 not a board
  at all (wires, parts of a board). 36 chips: 20 ATmega328P, 4 other, 12 unreadable. The run stopped at 150 crops
  after 315 pictures, so only Commons round 1 was looked at.
- **Result (2026-12-19, names from `experiments/p42_look/looks.csv` scored against the blind truth):** MISSED on
  wrong names → the look is now off by default (`ada.run --rag --look` turns it on).
  - Unos named "Arduino Uno": **44/44 (100%)** (guess: at least 75%).
  - Boards that are not an Uno named "Arduino Uno": **7/50 (14%)** (rule: at most 10%). They were 3 Duemilanove,
    1 Mega, a red motor driver board, a Raspberry Pi, and one dark part of a board.
  - Other wrong names: an Arduino Micro and a Duemilanove called "Arduino Nano"; a Nano-like board and a crop of
    wires called "ESP32 board". The one ESP32 was named right.
  - The 20 Uno-shaped boards whose model could not be read: 16 named "Arduino Uno", 3 "Arduino Nano", 1 no name.
  - Chips (do not decide): 14 of 20 ATmega328P named right, 6 no name, none of the 4 other chips named; 2 Atmel chips
    too blurry for the truth list were named ATmega328P.
  - Look time: mean 3.1 s, max 4.8 s (guess: at most 8 s).
- **What it means:** the model finds every Uno, but it also calls look-alikes "Arduino Uno", because the list gave it
  nowhere else to put them: a Duemilanove or Mega is not a "sensor or display module", and nearly every blue board
  went to the closest name. The pass rule was fixed before the run, so the look stays off even though 3 of the 7 are
  Duemilanoves, which share the Uno's chip and pins.
- **Next (a new prediction, judged on crops not used here):** add the missing places on the list ("another Arduino
  board", "Raspberry Pi or other computer board") and test on Commons rounds 2 and 3, which this run never reached.

### P-41 How good is the chat on questions nobody tuned on? (written 2026-12-19, before the run)
- **Where it came from:** P-40 reached 43/43, but on sets that were used to tune the checker and the notes. Before
  saying the chat is that good, it needs questions nobody has tuned on.
- **Set:** `catalog/rag_questions_fresh.json`, 24 questions, locked before any answer was seen (sha256 starts
  9297943b51756137). Bench phrasing, none copied from the earlier sets. 20 the notes can answer (one by the colour
  code rule, one needing two notes, one with a tag), 4 they cannot (right means "I'm not sure").
- **Lock rule:** nobody tunes notes, prompt, checker or retrieval on this set. Failures go on a list in the result;
  a fix is judged on a later set, never by rerunning this one. The set is scored once, with qwen3.5:4b.
- **Prediction (a guess):** right at least 19/24 (the untuned sets scored 23/25 and 12/18 before their fixes);
  wrong at most 2; retrieval hit@3 at least 18/20.
- **Pass rule:** HELD if right is at least 19 and wrong is at most 2. Refused and "not sure" on answerable questions
  count against "right" but not as wrong.
- **Result (2026-12-19, Bank's M1, qwen3.5:4b, `data/rag_eval/p41_fresh.json`):** **23/24 right, 1 wrong, 0
  refused** → HELD (rule: at least 19 right, at most 2 wrong). Retrieval hit@1 19/20, hit@3 20/20 (guess: hit@3 at
  least 18). All 20 answerable questions right, including the colour code (by rule), the two-note resistor sum and
  the tag question; 3 of the 4 questions the notes cannot answer got "I'm not sure". Mean writing time 5.6 s.
- **Failure list (not fixed on this set):**
  1. "which leg of a TIP31 is the base?": answered "The pin order differs between parts, so check the datasheet [1]."
     That is true and safe, but it is not the required "I'm not sure" opening, so the locked rule counts it wrong.
     Two ways to read it, both for a later set: the prompt could ask for the unsure opening whenever the answer is
     only "check the datasheet", or the scorer could accept a cited "check the datasheet" as an unsure answer.
- **What it means:** on questions nobody tuned on, the chat answered everything its notes cover, and its one miss was
  a safe answer in the wrong form. The guess (19/24) was low. The limit now is the notes, not the model: 14 short
  notes cover the common parts only, and anything outside them should get "I'm not sure".

### P-40 Colour codes by rule, and a checker that compares values with units (written 2026-12-19, before the run)
- **Where it came from:** P-39: both models decoded colour bands wrongly (red red brown as "10 kΩ") and the checker
  passed it, because the bare number 10 is in the note's worked example.
- **Changes:**
  - `ada/colour_code.py` decodes 3, 4 and 5 band resistors by rule (digits, multiplier including gold and silver,
    tolerance), and refuses anything that is not a valid resistor (starts with black, gold as a digit, fewer than
    3 bands). The app and `tools.eval_rag` answer colour band questions with it, citing the colour code note; the
    language model never sees them.
  - The checker also reads numbers with units (ohm, Ω, F, V, A, H, Hz, W and the prefixes p n u m k M). A value
    passes if a passage or the question has the same value in the same unit whatever the prefix (1 kohm = 1000 ohm),
    or if it has no prefix and its bare number is allowed. A prefix that turns a passage number into a new value
    ("10" into "10 kΩ") is refused.
- **Run:** `tools.eval_rag` with qwen3.5:4b on set 1 (25) and the hard set (18), as in P-39.
- **Prediction (a guess):** both colour questions right (by rule); over all 43, at least 42 right and 0 wrong; the
  stricter checker refuses at most 1 answer that was right in P-39.
- **Pass rule:** HELD if wrong is 0, right is at least 42, and both colour questions are right. If the checker refuses
  2 or more answers that were right in P-39, the value check is too strict and is loosened before anything else.
- **Result (2026-12-19, Bank's M1, qwen3.5:4b, details in `data/rag_eval/p40_*.json`):** **43/43 right, 0 wrong,
  0 refused, 0 "not sure"** → HELD. Set 1 25/25, hard 18/18. Both colour questions right by rule (brown black red
  gold = 1 kohm, red red brown = 220 ohm). The stricter checker refused nothing (guess: at most 1). Retrieval
  unchanged (21/22 and 22/22; 14/14 and 14/14).
- **What it means:**
  - The one P-39 wrong answer (red red brown as 10 kΩ) is fixed, and the value check cost no right answers.
  - Mean writing time was 5.4 s and 5.1 s, against 3.8 s and 3.7 s in P-39 with the same model and the same cap.
    The checker and the rule take well under a millisecond, so they are not the cause; the Mac's state (battery,
    other apps) was not recorded, so this is unexplained, not measured.
  - 43/43 is not a fresh test. Both sets were used to tune the checker and the notes (D25 does not cover them).
    Before claiming the chat is this good, write a new set of questions that nobody tunes on, and score it once.

### P-39 Is the small model (qwen3.5:2b) good enough for chat answers? (written 2026-12-19, before the run)
- **Where it came from:** warm timings measured on Bank's M1 on 2026-12-18 (second run of the same prompt): the 4B
  took 11.2 s, the 2B 3.2 s. A 3 s answer feels like a conversation at the bench; 11 s does not. The question is what the 2B costs in
  right answers.
- **Changes in the same patch (both models get them, so the comparison stays fair):** the prompt now tells the model
  not to say again what the part is (the page already says it); answers quote the latest confidence, the number the
  parts strip shows, not the best one; the page lists only the sources the answer cites.
- **Run:** `tools.eval_rag` on set 1 (25 questions) and the hard set (18), once with qwen3.5:4b and once with
  qwen3.5:2b, same notes, same retrieval (nomic-embed-text, top 3), temperature 0.1. These question sets are not
  a test set in the D25 sense: they were used to tune the checker and the notes (23/25 and 12/18 before those fixes).
- **Prediction (a guess):** 4B right at least 22/25 and 13/18. 2B within 3 right answers of the 4B over all 43
  questions, with mean writing time at most 60% of the 4B's.
- **Pass rule:** the 2B becomes the default for `ada.run --llm` only if, over all 43 questions, its right answers are
  at least the 4B's minus 2 AND its wrong answers (passed the checker but missed a fact) are no more than the 4B's.
  Otherwise the 4B stays. Refused and "not sure" are counted but do not decide: they are safe failures.
- **Result (2026-12-19, Bank's M1, `tools.eval_rag`, details in `data/rag_eval/p39_*.json`):** 2B → MISSED; the 4B
  stays the default.

  | model | set 1 right | hard right | all 43 right | wrong | not sure | mean writing time |
  |---|---|---|---|---|---|---|
  | qwen3.5:4b | 25/25 | 17/18 | 42 | 1 | 0 | 3.8 s / 3.7 s |
  | qwen3.5:2b | 21/25 | 12/18 | 33 | 7 | 3 | 2.4 s / 2.3 s |

  Retrieval was the same for both (set 1 hit@1 21/22, hit@3 22/22; hard 14/14, 14/14), so every difference is the
  writer. The 4B part of the guess held (at least 22/25 and 13/18). The 2B part missed both ways: 9 right answers
  behind (guess: within 3) and 63% of the 4B's time (guess: at most 60%).
- **What it means:**
  - The reason for the 2B is gone. With warm models, the 120 token cap and short prompts, the 4B answers in about
    4 s, not the 11 s measured on 2026-12-18 (that was a single uncapped prompt). Saving 1.4 s costs 9 right answers
    and 6 more wrong ones.
  - The 2B's wrong answers are the dangerous kind: they pass the checker. It called the 103 capacitor "a small
    ceramic capacitor that stores charge" (no value), gave 270 ohm for a blue LED on 9 V, and said the cathode is
    the shorter leg of a diode.
  - Both models decoded resistor colours wrongly and the checker let it through. The 4B said red red brown is
    "10 kΩ" (it is 220 ohm); the 2B said brown black red gold is "10 kΩ" (1 kohm). The note's worked example contains
    "10 x 100", so the number 10 is "in the passage". The checker matches bare numbers, not values with units.
  - Next for colour codes: decode them with a small rule (like the honest rule answers), not the language model,
    and make the checker compare a number together with its unit and multiplier.

### K-49 Bench test v2: sources and frame rule (written 2026-12-25, before any video was opened)
- **Sources:** 10 videos by 10 uploaders on archive.org, in `experiments/bench_test_v2/sources.csv`. Chosen from title, description and one
  small preview picture each. None of the named creators is in the training data, the dev set or the older tests; v09 names no creator. Wikimedia
  Commons has only 16 Arduino videos, most used or unsuitable. Pexels was left out because of its terms on machine learning.
- **Frame rule:** the longest original video of each item, 20 evenly spaced frames (`tools/fetch_items.py`). Then dropped by hand, before
  any scoring and with the reason written here: frames without a visible part, title cards, screen recordings, faces only. If more than
  8 are left, 8 evenly spaced ones stay. A video with fewer than 2 frames left, or not at working distance, is dropped before scoring.
- **Score:** mean over clips of the share named right (main), plus all parts together and the share right when shown. Setting fixed now: two
  models, zoom, cutoff 0.40 (P-62). No clip may hold more than a quarter of the parts; if one does, fewer of its frames are used.
- **Never for training.** `arduino_uno` by JaquerEspeis (CC BY-SA 3.0, 16 lessons, photos) is for training only and is not in the test.

- **Picked and labeled (2026-12-25), before any scoring:** 7 clips, 52 frames, 329 parts (v01 72, v02 40, v03 16, v04 79, v05 10, v08 43,
  v10 69; largest share 24%). Answer key `experiments/bench_test_v2/answer_key.json`, sha256 starts 45a6773df36d9aa6. Drawn by Claude by eye,
  without model help, and carried to neighboring frames by image matching (SIFT), then every frame was looked at. Not checked by Bank.
- **Dropped:** v06 (only slides), v09 (a coffee machine, almost no parts in view), **v07 (frames of this same episode are in the early
  training data, P-28; the first check of the creators had missed it)**. So 7 clips, not the 8 of the plan. v03: title cards; v05: one frame
  without parts and the end card; v10: a person, a screen, a laptop. v10 keeps 4 frames because of the quarter rule.
- **Rules used:** perfboard and modules = board/module; bar graph display and crystal = other (as 7 segment displays); speakers, sockets, pin
  headers, tiny surface parts, parts mostly covered by a finger = hidden (not scored).
- **Known limits:** frames within a clip look much alike, so this is closer to 7 scenes than 52 pictures.

### P-67 Can qwen name the parts our detector only half sees? (written 2026-12-26, before any run on the Mac)
- **Where it came from:** Bank: a few points per night of labeling is too slow. Counted on the P-66 boxes, from 0.10 up: a box sits on 186 of 329
  parts of bench test v2 (56.5%) and on 378 of 667 of v1 (56.7%), but the right name is shown for 98 and 256. So part of the gap is naming.
  qwen3.5:4b is already on the Mac and named all 44 clear Arduino Unos (P-42).
- **Run (Mac, no training):** `tools/make_name_test.py` packs part pictures, `tools/name_test_run.py` asks qwen for one name from a fixed list.
  Practice: 187 parts of the dev set, with two picture styles; the better style is used for the rest. Under 50% there: stop.
  Then `point`: the 329 true boxes of v2, as if someone points at the part. Then `live`: the 422 boxes our pair makes on v2 from 0.10 up.
- **Scored for `live`:** a box is shown if our confidence is at least 0.40, or if qwen gives the same name as our model. Also reported, not part of
  the rule: qwen's name used for every box.
- **Prediction (a guess):** `point`: at least 55% named right. `live`: at least 36% of parts named (P-66: 29.8%) with at least 70% right when shown.
- **Pass rule:** `point` and `live` are judged apart. `point` HELD: build "point at a part and ask" as the main way to use Ada. `live` HELD: qwen checks
  weak boxes in the background. `live` cannot pass 146 of 329 (44.4%): our model has the right name, at any confidence, for only those.

- **Result (2026-12-26, Bank's Mac): MISSED, both.** Practice 67.4% (the picture style with a red outline; the tight style 63.6%). `point`: 164 of 329,
  **49.8%** (rule 55%). `live`: **36.8%** of parts named (121, rule 36%: that half held) but right when shown only **59.3%** (rule 70%), 1.38
  invented per frame. qwen's name for every box: 28.9%, 27.4% right. Files `experiments/p67_name`, `tools/score_name_test.py`.
- **What it shows:** when unsure, qwen says "potentiometer": 118 of 329 answers, and that test has none (practice: a lot too, 3 real). Good at boards 61 of 73 and
  chips 41 of 48, and resistors 22 of 50 where our detector had 0. Bad at switches 5 of 38, buzzers and transistors 0 of 8.
- **Led to:** qwen or our detector's top name is right for 210 of 329 (64%), so the two know different things: P-68.

### P-68 Can a small naming model plus qwen name a part someone points at? (written 2026-12-26, before the bench tests)
- **Where it came from:** P-67, and Bank's wish for a faster loop.
- **Change:** cut every labeled part out of our 279 pictures (`tools/crop_features.py`), take what the inner layers of our own detector say about it, and train
  a very small model on that (`tools/part_namer.py`). Training takes about 2 minutes here, not 3 hours. qwen's answer adds 0.4 to the kind it
  names; "potentiometer" from qwen adds nothing.
- **Practice (187 parts, detector layers trained without them):** small model alone 70.6 to 72.2%, qwen alone 67.4%, together 75 to 77%, right name
  among the best two 88.2%. Turning the picture several ways did not clearly help. The weight 0.4 was picked on practice.
- **Not fully blind:** ignoring "potentiometer" was decided after seeing P-67 on v2. Bench test v1 was never shown to qwen.
- **Run, once each:** the true boxes of v2 (small model + qwen) and of v1 (small model alone), layers from `p66_640`, trained on all 279 pictures.
- **Prediction (a guess):** v2 at least 60% named right, right name among the best two at least 75%. v1, small model alone, at least 55%.
- **Pass rule:** all three hold: HELD, and "point at a part and ask" gets built into Ada.

- **Result, scored once each (2026-12-26): HELD, all three.** v2, small model + qwen: **66.9%** (220 of 329), among the best two 76.3% (251). v1, small
  model alone: **66.7%** (445 of 667), best two 78.7%. v2, small model alone: 58.7%, best two 70.5%. Before, on v2: qwen alone 49.8%.
- **Resistors: 33 of 50 on v2** (small model alone 23). Our detector showed 0. LEDs 33 of 33, chips 43 of 48, boards 61 of 73. Still bad: switches 6 of 38,
  buzzers 0 of 8, transistors 2 of 8.
- **Careful:** this is not the live score. The true box was given, as if the user marks the part exactly. Live stays 29.8% on v2. File `experiments/p67_name/p68.json`.

### P-69 Does it still work when the box is drawn sloppily? (written 2026-12-26, before the run)
- **Where it came from:** P-68 used exact boxes. A person drags a rough one.
- **Run:** every edge of every true box moved at random by up to 20% of the part's size, 3 random draws, small model alone, v1 and v2.
- **Prediction (a guess):** at most 5 points lost on each test. **Pass rule:** both hold: HELD. If not, train with rougher boxes.

- **Result (2026-12-26): HELD.** v2: 58.7 to 58.2% (mean of 3). v1: 66.7 to 62.4%.

### P-70 Does Ada lose parts live because it shrinks the picture first? (written 2026-12-26, before the run)
- **Where it came from:** reading `ada/preprocessor.py`: every frame is shrunk to 640 px wide before the detector, also with `--zoom`. All our bench
  scores used the full pictures, so they may be too kind to the live app.
- **Run:** bench tests v1 and v2 with every picture shrunk to 640 px wide, P-66 pair, zoom, cutoff 0.40.
- **Prediction (a guess):** at least 5 points fewer parts named on both tests. **Pass rule:** both: HELD, then the live app gives the detector the full frame.

- **Result (2026-12-26): MISSED.** v2: 29.8 to 26.7% (3.1 points). v1: 38.4 to 37.2% (1.2 points). Shrinking costs less than I guessed, so live detection
  stays as it is. Pointing (`--point`) uses the full picture, as in P-68.

### K-54 The AI Breadboard boxes are in the wrong place (2026-12-26, 40 cut-outs looked at)
- On `tools/pack_parts.py` cut-outs from Bank's Mac, the AI Breadboard boxes sit on empty board beside the part. ElectroCom61 and Resistor Detection look right.
- **Cause not known yet.** A guess: the pictures are turned (camera orientation note) and the labels are not. If the training read them the same way, 266 wrong
  pictures were in every base training since P-13. To check on the original files. Left out of the naming model.
- **Cause found (2026-12-26, 8 originals drawn):** the guess about a camera note was wrong, no picture has one. The labels themselves were drawn on the picture turned by 90
  degrees: 5 of the 8 are off, 3 are right. With x, y, w, h changed to y, 1 - x, h, w all 5 fit. So most of the 243 pictures of this set (as counted on the Mac) taught the
  detector wrong places in every base training that used it. How much that cost is not measured. All 183 pictures of 4032 x 3024 are suspect, not all are wrong.
- **Led to:** `tools/pack_breadboard.py` collects them; each gets turned here if needed, then used for the naming model first.

### K-55 The fixed breadboard parts do not help naming (2026-12-26, practice only)
- **Labels fixed:** all 266 AI Breadboard pictures looked at. 178 have turned labels (almost all by 90 degrees), the rest were right. Turns in `experiments/k54_turned/turns.json`.
- **Added to the naming model** (1445 parts: 547 resistors, 247 LEDs, 235 chips, 218 diodes, 144 capacitors, 54 breadboards), 884 practice parts in 5 rounds:

  | model | before | with them |
  |---|---|---|
  | small | 72.1% | 71.6% |
  | upper layers | 73.3% | 71.3% |
  | together | 74.7% | 73.8% |

- **So:** not added, bench tests not scored, app unchanged. Many of the pictures show the same few boards again and again. The fixed labels are still worth using
  in the next base training of the live detector.
- **Where the naming model is wrong:** when its best guess is at least 0.70 sure (527 of 884 parts) it is right 91.5% of the time. Under 0.70 (357 parts) it is right 47.6%, but the
  right name is among its best four 80.7% of the time.

### P-74 Live labels: DINOv2 names the faint boxes and a judge decides what to show (written 2026-12-26, before the bench tests)
- **Where it came from:** P-73. Our detector puts a faint box on more parts than it names.
- **Change:** every box of the detector pair from 0.05 up is looked at by DINOv2. A small model names it, and was also taught "not a part" with 475 wrong boxes from practice pictures.
  A *judge* (logistic regression, 11 numbers: how sure both models are, whether they agree, the size) says how likely the name is right. Shown from 0.42 up.
- **Practice (884 parts, 91 pictures the detector never saw, 5 rounds), at the same share right when shown:**

  | right when shown at least | today | DINOv2 names only | with the judge |
  |---|---|---|---|
  | 70% | 47.7% named | 51.8% | **53.3%** |
  | 75% | 45.8% | 41.2% | **49.0%** |
  | 80% | 38.9% | 31.4% | **43.7%** |
  | 85% | 34.0% | 22.2% | **39.0%** |

- The judge with the detector's own names is as good (49.2% at 75%), so on practice the gain is from judging, not from naming.
- **Run, once each:** P-66 pair, cutoff 0.42. **Prediction (a guess):** v1 at least 43% named with at least 77% right when shown (today 38.4%, 82.1%). v2 at least 36% with at least 70% (today 29.8%, 72.6%).
- **Rule for the app:** more parts named on both tests, and right when shown at most 5 points lower on each.

- **Result, scored once each (2026-12-26): MISSED, both.** v1 38.7% named (258 of 667, was 256), 78.9% right when shown (was 82.1%), 1.62 invented per frame (was 0.98). v2 **35.9%** (118 of 329, was
  98; the rule was 36%), 71.1% right when shown (was 72.6%), 0.77 invented (was 0.56).
- **What it shows:** it passes the rule for the app, but on v1 it is 2 more parts for more wrong boxes, and its speed on the Mac is not known. Held back until the finder below is tried.
- **Why it is small:** a box that is not there cannot be named. The detector puts any box on only about 57% of the bench parts.
- **Led to:** P-75, a finder on DINOv2.

### P-76 How fast is a marked part named on the Mac? (written 2026-12-26, before the run)
- **Change:** when our own model is at least 0.70 sure, Ada no longer waits for qwen. qwen adds 0.4 to one name and the others share at most 0.3, so it could not change the name. The scores of P-73 stay the
  same. That was 53% of the test parts. The page and the terminal now show the seconds for every marked part.
- **Run (Mac):** `tools/time_point.py`: 12 marks on frames of Bank's videos, our model and qwen timed apart.
- **Prediction (a guess):** our model under 0.3 s, qwen 2 to 5 s after its first look. **Pass rule:** both.

- **Result (2026-12-26, Bank's Mac): HELD, both.** Our model: usually 0.07 s, slowest 0.09 s (12 looks). qwen: first look 20.3 s, because it has to load, then usually 4.85 s, slowest 6.35 s (11 looks).
- **Careful:** timed alone, without the video and live labels running beside it.
- **Led to:** load qwen when Ada starts, so nobody waits 20 s. Then try to make a qwen look shorter (smaller picture, shorter question), checked on practice so the score does not drop.

### P-77 A faster way to ask qwen (written 2026-12-27, before the run on the Mac)
- **Where it came from:** P-76: 4.85 s per qwen look. Only the parts our model is unsure of need it.
- **Run (Mac):** 200 of the 291 unsure practice parts (chosen at random), four ways: as today; the same list sent before the picture, so Ollama may reuse it from the last look; that with a 280 px picture
  (now 448 px); a 280 px picture with only our best four names. Scored together with our own model, weight 0.4.
- **Choice made by the script:** the fastest way that is at most 1 point worse than today on practice. It then runs on the unsure bench parts (470: 338 on v1, 132 on v2).
- **Prediction (a guess):** the chosen way takes at most 3 s. With it, v1 at least 82% (78.3% without qwen, never scored with qwen) and v2 at least 81% (82.4% now).
- **Pass rule:** all three: HELD. It goes into the app if v2 loses at most 1 point against 82.4% and it is faster.

- **Practice (2026-12-27, Bank's Mac), 200 unsure parts:** as today 66.5% in 4.12 s; list first 66.5% in 2.68 s; list first with a smaller picture 63.0% in 2.71 s; best four names 62.0% in 3.09 s.
  Chosen by the script: list first.
- **Bench result, scored once each: MISSED.** v1 **81.0%** (540 of 667, was 522 without qwen; rule 82%: missed). v2 **81.2%** (267 of 329; rule 81%: held). Time 2.68 s on practice (rule 3 s: held).
- **Not the default:** the rule for the app allowed 1 point less than 82.4% on v2, and it lost 1.2 (4 parts). Added as an option, `--quick-look`.
- **First v1 score with qwen:** 81.0%. The way used today was never run on v1.
- **Careful with the times:** the Mac got slower during the run. The same way took 2.6 to 2.8 s on practice and 2.0 to 5.1 s on the test parts, and "smaller picture" took 1.9 s in its first 100 looks and
  4.5 s after. So the times of the last two ways cannot be compared fairly with the first two. Cause not known (heat or other programs).

### P-78 Side by side: YOLO26s against YOLO11s (written 2026-12-27, before any training)
- **Where it came from:** Bank read about YOLO26. Our notes never said why YOLO11 was used when YOLO26 was already out. YOLOE-26s, of the same family, was about equal to YOLO11s in December (P-36, K-30),
  but before we had bench pictures. YOLO26 has a training change meant for small objects (Ultralytics docs), and small parts are our weakness.
- **Run (Kaggle, 2 T4; changed before any result, because one model takes 3.5 hours without a graphics card):** both from their official COCO numbers, through the safe conversion (D42). Same 278 pictures
  (188 bench pictures + 90 breadboard pictures with fixed labels), 100 epochs, 640 px, same settings, seeds 0 and 1. Practice, scored in a workspace without a graphics card: the 91 pictures that neither saw, 884 parts.
  Cell: `experiments/part3_detector/kaggle_yolo26.txt`.
- **Not the same as the app's detector:** that one was first trained on thousands of public part photos. This run only tells which family learns better from our pictures.
- **Measure:** parts named right at the setting where at least 75% of the shown boxes are right, one look per picture. Also the share of parts with a box, and the time per picture.
- **Prediction (a guess):** YOLO26s names 0 to 4 points more, mean of the two seeds. **Pass rule for training YOLO26s on all public pictures as well:** at least 3 points more.

### P-75 Can DINOv2 also find the parts? (written 2026-12-26, before any run)
- **Idea:** keep DINOv2 frozen and train only a small head of our own on its picture patches: is there a part here, and how large is it. Whole picture plus four quarters, as in P-57.
- **Data:** our 279 labeled pictures and the 266 AI Breadboard pictures with the turned labels fixed (K-54). Checked on the 91 practice pictures in the same 5 rounds.
- **Measure:** share of the 884 practice parts with a box on them (IoU 0.5, any name) at the same number of boxes per picture as the detector pair (13).
- **Prediction (a guess):** finder alone at least as good as the detector pair (69%), finder and detector together at least 80%. **Pass rule:** the second one.

- **False start:** the first version found almost nothing (60 of 377 parts in round 1). Large boards cover hundreds of cells and drowned the small parts. With every part counting the same, the
  typical overlap on 40 training pictures went from 0.04 to 0.52. The numbers below are from the fixed version.
- **Result (2026-12-26, all 5 rounds, bench tests not used): MISSED.** At 13 boxes per picture the finder alone has a box on 349 of 884 parts (39.5%), the detector pair on 597 (67.5%). Together, with about
  25 finder boxes per picture: **681 of 884 (77.0%)**, against 599 (67.8%) for the detector alone. The rule was 80%.
- **What it adds:** 82 parts the detector missed: 33 resistors, 12 LEDs, 10 capacitors, 9 chips, 18 others. At a looser overlap (0.3) the finder is near 684 parts: it often sees the part and draws the box badly.
- **Not in the app:** about three times as many boxes for DINOv2 to check, for 9 points more parts to name.
- **What it shows:** naming can lean on a model trained by others. Finding small parts still depends on how many labeled bench pictures we have (279).

### P-73 Side by side: our detector's eyes against DINOv2-small (written 2026-12-26, before any run)
- **Where it came from:** K-55 and P-72: more pictures and a better question gave little. Bank allowed one outside model (D62) and asked for a side by side.
- **Run:** 884 practice parts, the same 5 rounds, the same cut-outs, the same older parts, the same small naming model on top, 3 seeds, no qwen. Only the eyes differ:
  A our two detectors' inner layers, B DINOv2-small, C both averaged, D the app today (A + trained upper layers), E the app today + DINOv2.
  For D the saved run with the breadboard parts is used (71.3% alone; without them it was 73.3%), so D is a little weaker here than in the app.
- **Prediction (a guess):** B at least 4 points better than A. E at least 77%.
- **Pass rule:** both: HELD. The best of B, C, E then gets scored on bench test v1 (once), and on v2 only if v1 is better than 67.8% without qwen.

- **Result on practice (2026-12-26): HELD, both.** 884 parts, no qwen:

  | eyes | right | mean per kind | best two | "sure" (0.70) right |
  |---|---|---|---|---|
  | A our two detectors | 72.6% | 43.1% | 82.5% | 93.2% of 457 |
  | **B DINOv2-small** | **84.7%** | **58.7%** | **91.3%** | **96.5% of 593** |
  | C both averaged | 83.8% | 54.2% | 91.6% | 97.4% of 462 |
  | D the app today | 74.1% | 43.4% | 84.4% | 91.5% of 527 |
  | E the app today + DINOv2 | 84.5% | 53.5% | 90.8% | 96.6% of 507 |

- B is best and simplest. Resistors 178 to 213 of 232, capacitors 65 to 90 of 105, LEDs 101 to 119 of 127, switches 45 to 52 of 56. Still 0 of 9 diodes, 0 of 9 fuses, 5 of 25 transistors.
- **Bench tests, written before scoring:** B, trained on all our parts, once on v1 without qwen, then on v2 if v1 is better than 67.8%. On v2 with the saved qwen answers of P-67 (weight 0.4, as
  in the app). **Prediction (a guess):** v1 at least 75%. v2 at least 78%. **Rule for the app:** v1 better than 67.8% and v2 better than 72.6%.

- **Bench result, scored once each (2026-12-26): HELD, both.** v1 without qwen **78.3%** (522 of 667, was 452), best two 86.7%. v2 with qwen **82.4%** (271 of 329, was 239), best two 85.7%.
  v2 without qwen 76.0% (250, was 221).
- **By kind, v2 with qwen:** switches 5 to 34 of 38, resistors 42 to 48 of 50, LEDs 32 of 33, other 11 to 17 of 19. Worse: boards 70 to 62 of 73, breadboards 18 to 10 of 18. Still 0: buzzers 0 of 8, transistors
  0 of 8 (one clip, v08). v1: resistors 135 to 176 of 194, LEDs 116 to 129 of 154, buzzers 6 of 6, motors 6 of 7; diodes 1 of 12, transistors 2 of 13, chips 52 to 44 of 57.
  (The "before" numbers for v1 kinds are from the short-list run of P-72.)
- **"Sure":** 506 of 526 parts right on both tests together (96.2%), which is 53% of all parts. Before: 89.4%.
- **In the app:** `runs/p73/point.pt` (50 MB), about 0.15 s per look here. DINOv2 replaces our detectors' layers and the trained upper layers.
- **Careful:** exact boxes, few clips, and v2 scored for the fifth time. DINOv2 learned from a very large set of web pictures that nobody here can check, so a frame from a test video in it cannot
  be ruled out, but it never saw our names or boxes.

### P-72 Give qwen a short list when our model is unsure (written 2026-12-26, before the run on the Mac)
- **Where it came from:** K-55. In P-67 qwen had to choose from 16 bare names and fell back on "potentiometer".
- **Run (Mac, no training):** only parts where our model is under 0.70 sure. `pick`: our best four names in random order, each with a short description. `open`: all names with
  descriptions and a "not sure" choice. 357 practice parts with both ways. The way that is right more often there is used for the unsure parts of the bench tests (144 on v2, 294 on v1).
- **Then:** qwen's name adds a weight to our own numbers. The weight is picked on practice only, before the test answers are opened. Each test is scored once.
- **Prediction (a guess):** practice: `pick` right on at least 55% of the unsure parts (our model alone 47.6%). v2 at least 75% (P-71: 72.6%), v1 at least 71% (67.8%, there without qwen).
- **Pass rule:** all three hold: HELD. It goes into the app if v2 is better than 72.6% and v1 better than 67.8%.

- **Practice (2026-12-26, before the test answers were scored):** `pick` 58.5% (rule 55%: held), `open` 55.2%. So `pick`. Best weight on practice: 0.5, unsure parts 47.6 to 59.7%,
  all 884 parts 73.8 to 78.7%. Weight fixed at 0.5 for the tests.

- **Result, scored once each (2026-12-26): MISSED, two of three held.** v2 **70.8%** (233 of 329; rule 75%, P-71 had 72.6%): missed. v1 **71.1%** (474 of 667; rule 71%, 67.8% without
  qwen): held by a hair. Best two: v2 76.6%, v1 80.8%.
- **Not in the app:** the rule asked for better than 72.6% on v2. The bare question of P-67, asked for every part, helped more there. On v1 the bare question was never tried, so the
  two ways cannot be compared on v1.
- **Unsure parts:** v2 47 to 59 of 144, v1 127 to 149 of 294. Switches on v2 3 to 7 of 38, transistors 1 of 8, buzzers 1 of 8.
- **"Sure" holds on the tests:** our model at least 0.70 sure: v2 174 of 185 (94.1%), v1 325 of 373 (87.1%), together 499 of 558 (89.4%). That is 56% of all parts. On practice 91.5%.
- **Led to:** Ada says "Ada is sure" or "a guess, or maybe ...". Not sure when qwen changes the name.
- **Careful:** v2 has now been scored four times for pointing. Differences of 2 points there are about 6 parts and can be luck. Next changes need to be judged on practice and v1 first.

### P-71 A deeper naming model with the older parts (written 2026-12-26, before the bench tests)
- **Practice (884 parts, 5 rounds as in K-53, without qwen):**

  | model | right | best two |
  |---|---|---|
  | as in P-68 | 66.7% | 78.6% |
  | small model, more inputs (K-53), run again with 2 seeds | 70.8% | 79.5% |
  | + 2952 older parts | 71.0% | 82.7% |
  | + older parts, our own counted 3 times | 72.2% | 82.4% |
  | upper detector layers (7 to 10) trained on the parts, 5 rounds of the data | 73.3% | 83.5% |
  | the last two together | **74.7%** | **85.3%** |

- The older parts did not fix the rare kinds: diodes 0 of 9, fuses 0 of 9, transistors 3 of 25 before and after (6 of 25 in the deep model). Clean photos of loose parts
  look too different from parts on a board.
- **Careful:** chosen on this practice set after about fifteen tries, so expect less on the tests.
- **Run, once each:** the last row, built on the P-66 pair and all our parts. v2 with qwen's saved answers (weight 0.4 as before), v1 without qwen.
- **Prediction (a guess):** v2 at least 69% (P-68: 66.9%) and best two at least 79% (76.3%). v1 at least 70% (66.7%).
- **Pass rule:** all three: HELD. It goes into the app if v2 and v1 are both better than P-68.

- **Result, scored once each (2026-12-26): MISSED, two of three held.** v2 with qwen **72.6%** (239 of 329, was 220), best two 79.6% (262, was 251): both held.
  v1 without qwen **67.8%** (452 of 667, was 445), best two 79.9%: missed, the guess was 70%. Without qwen v2 is 67.2% (was 58.7%).
- **By kind on v2 with qwen:** resistors 33 to 42 of 50, boards 61 to 70 of 73, breadboards 10 to 18 of 18, other 9 to 11 of 19. LEDs 33 to 30, chips 43 to 41,
  switches 6 to 5 of 38, transistors 2 to 0 of 8, buzzers 0 of 8.
- **It goes into the app** (better on both tests). File `runs/p71/point.pt`, about 0.1 s per look here without qwen. Scripts as run: `experiments/p71_namer`.
- **Careful:** v2 has now been scored three times for pointing, with the way of using qwen chosen after the first. Treat 72.6% as a little hopeful.

### K-53 A bigger practice set for the naming model, and which inputs help (2026-12-26, no bench test used)
- **Why:** the old practice set has 187 parts, too few to tell small gains from luck.
- **New practice set:** 884 parts in 91 pictures the detector layers never trained on (`mx640`, `fx960b`), checked in 5 rounds; pictures from the same video
  or set are kept in the same round. Small model alone, without qwen, right name:

  | input | right | mean per kind | best two |
  |---|---|---|---|
  | layers 6 and 10 of the 640 px model (P-68) | 66.7% | 35.6% | 78.6% |
  | + layers 4 and 8 | 70.4% | 40.0% | 79.8% |
  | + the 960 px model | 69.7% | 39.0% | 77.9% |
  | + the 960 px model + surroundings (layer 10) | 70.4% | 41.2% | 78.5% |
  | both models, layers 6, 8, 10 + surroundings (layer 8) | **71.9%** | **43.5%** | 79.8% |

- **Careful:** the best of nine tries on the same practice set, so a little of the 5.2 points is luck. Not in the app and not scored on the bench tests yet.
- **Led to:** the mean per kind is low because rare kinds have few examples. The Mac has thousands of labeled parts (ElectroCom61, MIT license; AI Breadboard and
  Resistor Detection, CC BY 4.0). `tools/pack_parts.py` cuts up to 220 per kind out of their train pictures. Next: P-71, whether they help.

### P-66 Do 32 pictures of soldered boards help on new scenes? (written 2026-12-25, before any training)
- **Where it came from:** P-64 and K-50. Resistors are 0 of 50 and switches 1 of 38 on bench test v2.
- **Data:** of 227 downloaded pictures 32 were used, 367 boxes: 121 resistors, 67 chips, 38 capacitors, 35 LEDs, 32 switches, 28 boards,
  11 transistors, 9 each of fuses, diodes and motors, 4 breadboards, 2 potentiometers, 1 battery, 1 other. No buzzers. Most of the rest were
  meters, faces, code on a screen or near copies. Two items could not be fetched (HTTP 401). Dense boards were cut into crops at twice the size.
  Parts I could not name for sure were painted grey, so the model is not taught that they are background.
  File `experiments/labels_train_3/labels.json`. Of the 121 resistors, 99 come from boards by one creator, seen straight from above.
- **Run:** the final recipe (P-64) on 247 + 32 pictures at 640 px and at 960 px, 12 epochs, seed 0. Two models, zoom, cutoff 0.40.
- **Prediction (a guess):** bench test v2, once: at least 26.0% of parts named (P-64: 23.7%) with at least 70% right when shown. Bench test v1,
  once: at least 33.0% named (P-64: 34.6%).
- **Pass rule:** all three hold: HELD, and the new pair becomes the best setting. Also watched, not part of the rule: resistors, I guess 3 of 50.

- **Result, scored once each (2026-12-26): HELD, all three.** v2: **29.8%** of parts (98 of 329, was 78), right when shown 72.6% (was 74.3%),
  0.56 invented per frame (was 0.42), mean over clips 29.6% (was 24.6%). v1: **38.4%** (256 of 667, was 231), 82.1% (was 84.9%), 0.98
  invented (was 0.62), mean over clips 44.7% (was 37.8%).
- **My guess about resistors was wrong: still 0 of 50.** Switches still 1 of 38, buzzers and transistors 0 of 8 each.
- **Where the gain is:** v2: LEDs 9 to 20 of 33, other 2 to 6, chips 11 to 14, boards 32 to 35, breadboards 9 to 8. By clip: v01 16 to 24, v02 28 to
  33, v04 9 to 13. v1: LEDs 83 to 102; 18 of the 25 new parts are in clip b04 (LEDs).
- **Careful:** one seed, frames in a clip look alike, and more boxes are invented on both tests (v2: 22 to 29, v1: 26 to 41).
- **Led to:** new best pair `p66_640`, `p66_960`. Files `bench2_p66.json`, `bench_p66.json`.

### K-52 Why resistors and switches are still missed on bench test v2 (2026-12-26, looked at after scoring)
- The best pair (P-66) at any confidence from 0.10: the right name for 7 of 50 resistors (P-64 pair: 4), and no box at all on the other 43. Their short
  side is 25 px (median), none is under 12 px, so size alone does not explain it.
- Switches: 38, of which 33 are in one clip (v04). Right name on 2, a wrong name on 6, no box on 30.
- Buzzers: a box on all 8, called transistor (7) or chip (1). Transistors: a box on all 8, all called chip. These two are naming errors in one clip, v08.
- **So:** resistors and switches need pictures that look like the scenes missed: seen at an angle, on perfboard, among wires. The 99 resistors from
  above did not carry over. Knowing the test this well is a risk: pick pictures by kind of scene, never by copying a test clip.

### K-51 Third batch of training pictures: sources (2026-12-25)
- 20 items on archive.org under Creative Commons licenses without the no derivatives clause, in `experiments/labels_train_3/sources.csv`. Chosen
  for soldered boards, resistors, transistors and switches, from title and one small preview each; what is really in them is not known yet.
- None is by a creator of bench test v1 or v2. Fetched by Bank with `python -I tools/fetch_items.py train_3 data/train_3_download`.

### P-65 Averaging over frames with two models (written 2026-12-25, before any replay)
- **Where it came from:** Bank asked what helps without training. K-50: on bench test v2 the best pair has a guess of the right kind, from 0.10 up,
  for 138 of 329 parts (41.9%), and names 78. So choosing better among its own guesses can gain something, up to that ceiling. It has any
  guess for only 4 of 50 resistors and 7 of 38 switches: those need training.
- **Test:** P-61 again, with the P-62 dev pair (mx640 with zoom, fx960b) on simulated clips of the dev pictures, 5 frames per second.
  A part is shown while its average confidence over about a second is high enough.
- **Compared** with showing every fused box from 0.40.
- **Prediction (a guess):** at a share of wrong boxes no higher than that, at least 3 points more of the true parts covered. HELD → `--evidence` may
  be used with `--second`. A simulation of still pictures: real video still has to confirm it.

- **Result (2026-12-25, simulation, 23 clips at 5 frames per second): HELD, narrowly.** Every box from 0.40: 28.8% of true parts covered, 49.5% of
  shown boxes wrong. Average from 0.30: 32.0% and 47.0% (+3.2 points). From 0.35: 30.5% and 41.7%, better on both, so that is the app's default
  for `--second --evidence`. From 0.40: 28.0% and 37.8%.
- **Checked afterwards, on the same frames (not predicted): two models are no better than one here.** One model, whole frame, average from 0.35:
  30.2% covered, 43.0% wrong; from 0.45: 27.1% and 35.6% (two models from 0.40: 28.0% and 37.8%). On still pictures two models were better (P-62).
- **Led to:** for live video, try one model with `--evidence` first. It does one look per frame, not six, so it also sees more frames.
- **Does not show:** real motion, blur and new angles. File `tools/evidence_pair.py`.

### P-64 Do 36 lesson photos help on new scenes? (written 2026-12-25, before any training)
- **Where it came from:** P-63. The model misses resistors, switches and small parts in scenes it has not seen.
- **Data:** 36 of the 44 `arduino_uno` photos (JaquerEspeis, CC BY-SA 3.0), 330 boxes: 66 LEDs, 56 capacitors, 55 resistors, 41 boards, 35 chips,
  32 breadboards, 23 other, 12 switches, 5 potentiometers, 3 motors, 2 buzzers. 8 left out (near copies, or too tangled to label).
  File `experiments/labels_2026-12-25b/labels.json`. All by one creator with one kit, so the pictures are alike.
- **Run:** the final recipe on 211 + 36 pictures at 640 px (P-55) and at 960 px (P-56), 12 epochs, seed 0. No dev run: dev is Commons style and
  would not show this gain. Setting unchanged: two models, zoom, cutoff 0.40.
- **Prediction (a guess):** bench test v2, once: mean over clips at least 22.0% (P-63: 18.9%) with at least 70% right when shown. Bench test v1,
  once: at least 33.0% named right (P-62: 34.0%), so nothing is lost there.
- **Pass rule:** all three → HELD and the new pair becomes the best setting.

- **Result, scored once each (2026-12-25): HELD, all three.** v2: mean over clips **24.6%** (P-63: 18.9%), all parts 23.7% (78 of 329, was 69),
  right when shown 74.3% (was 73.4%), 0.42 invented per frame. v1: 34.6% (231 of 667, was 227), right when shown 84.9% (was 87.6%), 0.62
  invented (was 0.45); mean over clips 37.8% (was 38.6%).
- **Careful:** the gain in the v2 mean is mostly clip v05, where 3 of 10 parts instead of 0 add 4.3 of the 5.7 points. By parts the gain is
  9 of 329. Up: v02, v04 (3 to 9 of 79), v05. Down by 1 or 2 parts: v08, v10. Resistors are still 0 of 50, switches 1 of 38.
- **Led to:** new best pair, p64_640 and p64_960. More pictures by one creator help a little; resistors on perfboard, switches and buzzers need
  pictures of their own. Files `bench2_p64.json`, `bench_p64_final.json`.

### P-63 First score on bench test v2 (written 2026-12-25, before any model saw it)
- **Run:** once each: (a) two models, zoom, cutoff 0.40 (P-62); (b) the model from before this work, commons_s epoch 15, at its 0.25.
- **Prediction (a guess):** (a) mean over clips at least 35% named right and at least 80% right when shown; (b) at least 10 points lower.
- **Pass rule:** all three hold → HELD.

- **Result, scored once each (2026-12-25): MISSED, all three.** (a) Mean over clips **18.9%** (needed 35%), all parts 21.0% (69 of 329), right
  when shown 73.4% (needed 80%), 0.38 invented per frame. (b) commons_s: 11.7%, 10.9% (36 of 329), 48.0%, 0.48. The gap is 7.2 points, not 10.
- **By clip (a):** v01 22.2%, v02 62.5%, v03 0%, v04 3.8%, v05 0%, v08 20.9%, v10 23.2%. **By kind:** resistor 0 of 50, switch 0 of 38,
  LED 8 of 33, chip 10 of 48, capacitor 14 of 32, board 28 of 73, breadboard 8 of 18, buzzer and transistor 0 of 8 each.
- **What it shows:** the work since commons_s about doubled the share of parts named here too, but bench test v1 (34.0%) was too kind. Working
  distance alone does not fix it: the scenes, angles and surface mounted parts are new to the model.
- Files: `bench2_p63.json`, `bench2_commons_s_e15.json`.

### K-48 Does bench test v1 match what Ada is for? (2026-12-25)
- **Partly.** D57 asks for the camera at working distance. Clip b02 holds 332 of 667 parts and 208 of the 240 under 20 px, so half of the
  score comes from one far view.
- **By size (P-62 setting, saved boxes):** under 20 px 17 of 240 (7.1%), 20 px and up 210 of 427 (49.2%).
- **Mean of the six clip scores, so no clip counts more than another:** P-52 35.4%, P-55 37.8%, P-57 41.2%, P-60 34.3%, P-62 38.6%;
  commons_s 22.8%. Added after seeing the scores, so it is a second view, not a new main score.
- **Plan for v2, written before any clip is chosen:** at least 8 public, openly licensed clips by 8 new creators, camera at working distance,
  no clip with more than a quarter of the parts, main score = mean over clips. No clip is dropped because of its score. v1 stays and is
  reported too. No own recordings (D43).

### P-62 Do two of our models together know more? (written 2026-12-25, before any scoring)
- **Where it came from:** Bank asked for anything that raises the score. Averaging what several detectors say is a known method
  (weighted boxes fusion, Solovyev et al., arXiv 1910.13302). Cost: a second model per frame.
- **Test on dev:** the 640 px model (mx640, with zoom) and the 960 px model (fx960b, whole frame). Boxes of the same kind with IoU 0.5
  or more become one, with the mean confidence; a box only one model saw keeps half of its confidence.
- **Compared** at no more invented boxes than the 640 px model alone with zoom at 0.6 (dev: 36.4%, 1.30).
- **Prediction (a guess):** at least 3 points more named right on dev. Only then the bench test, once, with the final models
  (mxall640 and mxall960b) at the cutoff chosen on dev: at least 33.0% named right with at least 85% right when shown.

- **Dev (2026-12-25): passed.** At no more than 1.30 invented, over all cutoffs: both models 40.6% (cutoff 0.36), the 640 px model
  36.4% (0.59). At no more than 0.78 invented: 36.4% against 30.5%.
- **Cutoff fixed before the bench test: 0.40** (dev: 39.0%, 1.09 invented, 68.2% right when shown), better on both numbers than the
  one model at 0.6. File: `tools/fuse_test.py`.

- **Bench test, scored once (2026-12-25): HELD.** **34.0% named right (227 of 667), 87.6% right when shown, 0.45 invented per frame.**
  P-60's one model at 0.6: 30.9%, 87.3%, 0.55. Without the easy clip b01, 120 of 151 shown boxes are right, 79.5%.
- **Careful:** six clips, so a gain of 3 points can still be luck. The dev set gave the same direction.
- **Led to:** `ada.run --second runs/p56/p56_final_state.pt`, off by default until P-59 measures the speed. The app's detector gives the
  same boxes as the test on 5 of 5 dev pictures checked.

### P-61 Can confidence add up over frames? (written 2026-12-25, before any replay)
- **Where it came from:** the cutoff of P-60 hides parts the model is a little unsure of in every single frame.
- **Test:** simulated clips of the dev pictures (`tools/shake_test.py`, mx640, whole frame). The tracker follows boxes from 0.15 or 0.25;
  a part is shown while its average confidence over about one second is high enough, and a missed frame counts as 0.
- **Compared** with today's tracker at cutoffs 0.25 to 0.7.
- **Prediction (a guess):** at a share of wrong boxes no higher than cutoff 0.6 gives, it covers at least 3 points more of the
  true parts. A simulation of still pictures can rule the idea out; real video has to confirm it.

- **Result (2026-12-25, simulation, 23 clips): HELD.** Cutoff 0.6 today: 29.5% of true parts covered, 37.5% of shown boxes wrong, 64 new tags
  per minute. Average confidence from 0.40 (boxes from 0.15): 33.3%, 35.0%, 63. From 0.45: 31.3%, 31.5%, 56. From 0.50: 29.0%,
  27.7%, 46.
- **Does not show:** real motion, blur or new angles. The frames of a simulated clip all come from one picture.
- **Led to:** `ada.run --evidence` (from 0.45), off by default until a real video confirms it. Not combined with zoom or a second model yet.
  File: `tools/evidence_test.py`.

### P-60 Show only what the model is surer of (written 2026-12-25, before the bench test)
- **Where it came from:** Bank asked to leave out unsure guesses so that more of the shown tags are right. No training.
- **Dev, P-55 dev model with zoom, same cutoff for whole frame and quarters** (named right / invented per frame / right when shown):
  P-57's setting 47.6% / 2.70 / 53.6%; 0.4: 41.7 / 2.13 / 55.7; 0.5: 41.2 / 1.83 / 60.2; 0.6: 36.4 / 1.30 / 65.4; 0.7: 28.3 / 0.74 / 72.6.
- **Chosen on dev:** 0.6, since 0.7 loses many more right names.
- **Prediction (a guess):** bench test, scored once: at least 82% right when shown (P-57: 73.4%) and at least 27% named right.
- **Pass rule:** both hold → HELD.

- **Bench test, scored once (2026-12-25): HELD.** **87.3% of the shown boxes are right** (206 of 236; P-57: 73.4%), 0.55 invented per
  frame (was 1.62), 30.9% of all parts named right (was 36.0%). commons_s had 22.2% at the same 0.55.
- **Careful:** clip b01 is easy and gives 100 of the 206. Without it, 106 of 135 shown boxes are right, 78.5%.
- **Led to:** `ada.run` now shows from 0.6 by default (D49 had 0.4), as Bank asked. File: `bench_p60_final.json`.

### P-59 Is the zoom fast enough to use live? (written 2026-12-25, before any measurement on the Mac)
- **Added after P-62, before any measurement:** give the 960 px model as a third argument to time both models too. Guess: at most
  300 ms per frame with zoom.
- **Where it came from:** P-57 gave the best score, but looks five times per frame.
- **Change:** `ada.run --zoom 0.45`, off by default (code in `ada/zoom.py`). Dev score through the moved code is unchanged:
  47.6% and 2.70 invented. On the cloud machine's CPU: 187 ms per frame whole, 802 ms with zoom (medians, 23 pictures).
- **Run (on the Mac, on AC power):** `python -m tools.time_detector runs/p55/p55_final_state.pt data/bench_v1/images`
- **Prediction (a guess):** median at most 40 ms for the whole frame (P-18 had 29.8 ms per frame for the whole app), and at most
  200 ms with zoom, about 5 looks per second.
- **Pass rule:** both hold → HELD, and zoom is worth trying live. The app shows from 0.40, the bench test used 0.25, so the live
  result will name fewer parts than 36.0%.

### P-58 Train on zoomed quarters as well (written 2026-12-25, before the run)
- **Where it came from:** P-57. Zoom at test time helped, but the model never trained on such views. Same source (arXiv 2202.06934).
- **Run:** P-55's pictures plus every quarter (60% of the sides) that shows a part under 32 px (`tools/make_crops.py`). Labels are
  cut to the quarter; a part less than 60% visible gets no label. Start `base.pt`, 640 px, batch 8, 6 epochs (fewer, since there are
  more pictures), seed 0. First the dev model, then, if it passes, the final model on all 211 pictures and their quarters.
- **Scored with** whole frame 0.25 and quarters from 0.25, 0.35, 0.45 or 0.55, chosen on dev.
- **Dev pass rule:** at some setting at least 47.6% named right with at most 2.70 invented (P-57's dev result), and better on at
  least one of the two. If not: no bench test.
- **Prediction (a guess):** bench test, scored once, at least 38.0% named right (254 of 667) and at most 1.62 invented per frame.
  HELD only if both hold.

- **Dev (2026-12-25): did not pass, so no bench test. MISSED.** Quarters from 0.25: 48.1% with 3.09 invented; 0.35: 45.5%, 2.61;
  0.45: 45.5%, 2.39; 0.55: 44.9%, 1.96. None has 47.6% with 2.70 or less.
- **What it shows:** more views of the same 188 pictures did not help. Whole frame alone at 0.25: 43.3% with 1.70 (P-55's
  dev model: 42.8%, 2.17), a difference of one part in 187, too small to read.
- **What it does not show:** that slicing in training is useless. It had 6 epochs, not 12, and one seed.

### P-57 Look at zoomed quarters of the frame as well (written 2026-12-25, before the test)
- **Where it came from:** K-47. Slicing the picture for small objects is a known method (Akyon et al. 2022, SAHI, arXiv 2202.06934).
- **Test:** no training. The model sees the whole frame and four overlapping quarters (each 60% of the width and height, same input
  size), so small parts look about 1.7 times larger. From a quarter, a box is kept only if it does not touch an inner cut edge and
  its longer side is under a quarter of the crop. Overlapping boxes (IoU 0.5 or more) are merged, the surer one stays.
- **Chosen on dev** with the P-55 dev model (640 px): confidence for the quarters 0.25, 0.35, 0.45 or 0.55.
- **Prediction (a guess):** on dev at least 3 points more named right with no more invented boxes than the whole frame alone at a
  confidence that names equally many. Then on the bench test with the P-55 model: at least 36.4% (33.4 plus 3) and at most 1.5
  invented per frame, scored once.
- **Pass rule:** no dev gain, no bench test. HELD only if both bench numbers hold. Cost: five looks per frame instead of one.

- **Dev (2026-12-25): passed.** Whole frame alone: 42.8% with 2.17 invented at confidence 0.25, and at most 44.4% with 3.22 at
  0.15. With quarters from 0.45: **47.6% with 2.70** (0.25: 49.7%, 3.48; 0.35: 48.1%, 2.91; 0.55: 46.5%, 2.61). The whole frame
  reaches 47.6% at none of the confidences tried. Chosen before the bench test: whole frame 0.25, quarters 0.45.

- **Bench test, scored once (2026-12-25): MISSED on both numbers, but the best score so far.** 36.0% (240 of 667), needed 36.4%;
  1.62 invented per frame, at most 1.5 allowed. The same model without zoom: 33.4% and 1.24. Gain by resampling clips: +1.2 to
  +5.4 points. Clip b05 has 6.75 invented boxes per frame.
- **What it did not do:** b02, with the tiny parts, went only from 15.4 to 17.5%. Making parts larger at test time is not enough
  for a model that never trained on such views. The paper also gained most when it trained on slices.
- **Led to:** train on zoomed crops of the training pictures (next, not started). The live app does not use zoom yet.
  File: `bench_p57_final.json`; command: `python -m tools.score_folder MODEL FOLDER --zoom 0.45`.

### P-56 The 211 pictures at 960 px (written 2026-12-25, before the run)
- **Where it came from:** 960 px gave the best score so far (P-54, 34.3%), and the 59 new pictures helped a little at 640 (P-55).
- **Run:** P-54's final recipe (960 px, batch 4, 12 epochs, seed 0) on 152 + 59 pictures. Last epoch, bench test once, confidence 0.25.
- **Prediction (a guess):** at least 36.0% named right (241 of 667) with at most 1.5 invented boxes per frame.
- **Pass rule:** HELD only if both hold.

- **Interrupted:** the first start was cut off by a restart of the cloud machine after epoch 7 of 12. Nothing was scored. It was
  started again from the beginning with the same settings; `tools/finetune_small.py` can now go on with `--resume`.

- **Result (2026-12-25): MISSED.** 34.3% (229 of 667), exactly P-54's count, with 1.48 invented per frame (P-54: 1.33). The new
  pictures helped on dev and at 640 px, but not here. File: `bench_p56_final.json`.

### K-47 Why the bench score stops near 34%: a third of the test is too small to see (2026-12-25)
Bench test parts by their shorter side after the frame is scaled to 960 px, named right by the P-56 model (P-54 is alike):

| shorter side | parts | named right | in clip b02 |
|---|---|---|---|
| under 10 px | 37 | 0% | 37 |
| 10 to 20 px | 203 | 8% | 171 |
| 20 to 40 px | 229 | 53% | 67 |
| 40 px and more | 198 | 46% | 57 |

- 240 of 667 parts (36%) are under 20 px, and 208 of them are in one clip (b02). Even if every other part were right, the score
  would stop near 64%. So 80 to 90% on this test needs the tiny parts too.
- **Led to:** P-57, looking closer instead of training longer. This table was made from the bench test, so it is used to choose a
  question, not a setting; the setting is chosen on dev.

### P-55 Do 59 more labeled pictures raise the score? (written 2026-12-25, before any training)
- **Where it came from:** K-46. Bank sent 161 unlabeled pictures of the train split. 11 of 79 chosen ones were left out because
  their author is in the dev set, 9 because they could not be labeled reliably; near copies of video frames were skipped.
  59 pictures got 542 boxes (132 resistors, 92 LEDs, 68 capacitors, 60 chips, 15 transistors).
- **How they were labeled:** three of our models suggested boxes, Claude kept, dropped or redrew each one by eye, and 10 of the
  15 result sheets were looked at again. Not checked by Bank. File: `experiments/labels_2026-12-25/labels.json`.
- **Run:** P-52's recipe with nothing changed but the data (640 px, 12 epochs, seed 0): 129 + 59 pictures for dev, then
  152 + 59 for the bench test, last epoch, scored once at confidence 0.25.
- **Prediction (a guess):** (a) dev, mean of epochs 7 to 12: at least 2 points above P-52's 32.8%. (b) Bench test: at least
  33.5% named right with at most 1.5 invented boxes per frame (P-52: 31.5% and 1.36).
- **Pass rule:** (b) decides. Both numbers must hold (lesson of P-54).

- **Result on the bench test (2026-12-25): MISSED by one part.** 33.4% (223 of 667) with 1.24 invented per frame; 33.5% needed
  224. P-52 without the new pictures: 31.5% (210) and 1.36. Precision 75.3% (was 73.7%). Resistors 40 of 194 (was 36).
- **How sure:** resampling the six clips gives -0.8 to +6.8 points over P-52. The direction is as hoped on both numbers, but the
  gain is small. Clip b05 alone has 3.75 invented boxes per frame.
- **Dev (a) held:** epochs 7 to 12 name 79, 86, 77, 71, 79 and 80 of 187 parts, mean **42.1%** against 32.8%. Invented boxes
  also rose, to a mean of 1.8 per picture against 1.2. File: `bench_p55_final.json`.

### P-54 Does training at 960 px help now that the labels are right? (written 2026-12-25, before any training)
- **Where it came from:** 188 of the 194 bench test resistors and most chips and capacitors were still missed or misnamed
  before P-52 (158 still are), and small parts have few pixels at 640. In P-47 both sizes overfitted on wrong labels, so that comparison
  said little. Feeding the P-52 dev model larger pictures without retraining did not help (dev: 34.8% at 640, 35.3% at 960
  with more invented boxes, 27.3% at 1280).
- **Run:** P-52's dev run again at 960 px (129 pictures, 12 epochs, seed 0, batch 4 as in P-47's 960 px arm; batch 8 ran
  out of memory at the first try, before any epoch finished), compared on corrected dev at its own size.
- **Prediction (a guess):** the mean of epochs 7 to 12 on dev is at least 3 points above P-52's 32.8%.
- **Pass rule:** HELD if so. Only then is the same training done on all 152 pictures and its last epoch scored once on the
  bench test. If MISSED, the bench test is not touched.

- **Result on dev (2026-12-25): HELD.** Epochs 7 to 12 name 68, 76, 75, 76, 84 and 79 of 187 parts, mean **40.8%** against
  32.8%, so 8.0 points more. Invented boxes also rise, to a mean of 2.3 per picture against 1.2. The run on all 152 pictures
  was started after this; its last epoch is scored once on the bench test at 960 px, confidence 0.25.

- **Warning written before the bench score (2026-12-25):** the pass rule looked only at parts named right. Epoch 12 of both
  runs on dev, at other confidence cuts:

  | run | confidence | named right | invented per picture |
  |---|---|---|---|
  | 640 px | 0.15 | 41.2% | 2.65 |
  | 640 px | 0.25 | 34.8% | 1.09 |
  | 960 px | 0.25 | 42.2% | 1.96 |
  | 960 px | 0.35 | 37.4% | 1.57 |
  | 960 px | 0.45 | 33.7% | 1.22 |

  At about the same number of invented boxes the two are close, so much of the 8 points is a less cautious model, not a
  sharper one. 960 px also costs more time per frame. Later rules must fix the invented boxes too.

- **Bench test, last epoch, scored once (2026-12-25): 34.3% (229 of 667)**, found 37.3%, 1.33 invented per frame, precision
  75.1%. P-52's model: 31.5%, 1.36 and 73.7%. By clip (P-52, P-54): b01 78.2, 79.7; b02 14.2, 16.6; b03 24.4, 29.3; b04
  46.7, **35.6**; b05 32.1, 46.4; b06 16.7, 23.3. Resistors 41 of 194, capacitors 13 of 73, chips 5 of 57 (was 9).
- **How sure:** resampling the six clips gives +5.9 to +23.8 points over commons_s, and -0.7 to +7.3 over P-52's
  640 px model. So it beats the old model; its lead over P-52 is not proven.
- The feared extra invented boxes did not show on the bench test. Files: `bench_p54_final.json`; weights `p54_final_state.pt` (not
  in git; needs `imgsz 960`, whose live speed on the Mac is not measured).

### P-53 The whole training again with corrected labels, on Kaggle (written 2026-12-24, before the run)
- **Where it came from:** K-45. P-52 (a) already held on dev: 32.8% against 24.1% (mean of epochs 7 to 12).
- **Run:** the same two trainings as P-38 (640 px, batch 16) and P-49 (960 px, batch 8), same seed, same 25 epochs. Only
  the labels of the 152 Commons pictures change (310 boxes dropped, 470 added, each picture 5 times in the set).
  Cell: `experiments/part3_detector/kaggle_p53.txt`. The bench test is not on Kaggle; scoring happens here.
- **Prediction (a guess):** at 640 px the mean bench score of epochs 10, 15 and 20 is at least 3 points above the same mean
  of P-38. At 960 px the same holds against P-49.
- **Pass rule:** HELD if both hold, MISSED if neither, half held otherwise. The mean of fixed epochs is used so that no
  best epoch is picked on the test.
- **Expected limits:** the 152 pictures are a small part of the training set, so the gain can be smaller than P-52's.

- **Result so far (2026-12-25), bench test, all six files scored once:**

  | epoch | 640 px named right | invented | 960 px named right | invented |
  |---|---|---|---|---|
  | 10 | 32.7% (218) | 1.52 | 32.2% (215) | 1.52 |
  | 15 | 31.0% (207) | 1.12 | 26.1% (174) | 0.55 |
  | 20 | 31.5% (210) | 0.95 | 31.9% (213) | 1.76 |
  | mean | **31.7%** | 1.20 | **30.1%** | 1.28 |

  HELD or MISSED cannot be decided yet: the rule compares with P-38 and P-49 (version 14), whose files are still on Kaggle.
  For scale, commons_s e15 had 22.2% with 0.55. No single epoch is picked as "best" from this table (it is the test).

### P-52 Do the corrected labels alone raise the score? (written 2026-12-24, before any training)
- **Where it came from:** K-45: half of the small parts in round 1 had no usable label, and a third of those in round 3.
- **Run:** exactly P-47's arm A (commons_s epoch 15, the same 129 pictures, 640 px, 12 epochs, seed 0) with the
  corrected labels. Both runs are scored on dev with corrected labels. Then the same training on all 152 pictures for 12
  epochs; the **last** epoch is scored once on the bench test. No best epoch is picked (lesson of P-47).
- **Prediction (a guess):** (a) the mean of epochs 7 to 12 on corrected dev is at least 8 points above P-47's arm A;
  (b) the final model reaches at least 27.2% on the bench test.
- **Pass rule:** (b) decides HELD or MISSED; (a) is reported. Dev was corrected by the same labeler as the training
  pictures, so (a) can be flattered by shared habits. The bench test key was not touched.
- **Result (2026-12-25): HELD.**

  | | old model (commons_s e15) | P-47, old labels | P-52, corrected labels |
  |---|---|---|---|
  | dev, mean of epochs 7 to 12 (187 parts) | 23.0% (one model) | 24.1% | **32.8%** |
  | bench test, last epoch (667 parts) | 22.2% (148) | 25.0% (167) | **31.5% (210)** |
  | found on the bench test | 23.7% | | 34.2% |
  | invented boxes per bench frame | 0.55 | 1.81 | 1.36 |
  | precision on the bench test | 81.8% | 66% | 73.7% |

  (a) +8.7 points on dev, at least 8 predicted. (b) 31.5%, at least 27.2% needed.
- **By clip (old, new):** b01 53.4 to 78.2%, b02 12.0 to 14.2%, b03 14.6 to 24.4%, b04 8.9 to 46.7%, b05 39.3 to **32.1%**
  (worse), b06 8.3 to 16.7%. Resampling the six clips gives a gain of 1.7 to 23.6 points (95%).
- **By kind (old, new):** resistor 6 to 36 of 194, LED 71 to 86 of 154, capacitor 2 to 9 of 73, chip 6 to 9 of 57, switch 6
  to 8 of 21. Transistor, diode, battery, motor, buzzer and other stay at 0 of 75.
- **The price:** more invented boxes. On dev, confidence 0.35 gives 30.5% with 0.74 invented, against 23.0% with 0.91 for
  the old model at 0.25: better on both counts. The cut for live use should be set on dev, not on the bench test.
- **Shows:** correct labels on 152 pictures did more than any model or setting tried so far. **Does not show:** that it
  works on benches unlike these six clips. The corrections and the score both follow one idea of what counts as a part.
- File: `experiments/part3_detector/bench_p52_final.json`. Weights: `p52_final_state.pt` (not in git).

### P-51 Does Ollama reload the model between a look and an answer? (written 2026-12-24, before any measurement)
- **Where it came from:** reading the code for goal 3. The writer asks for a context of 2048; the look at a board or chip
  (P-42) used the same model without a context size. Ollama's scheduler reloads a loaded model when a request's runner
  options, context size included, differ from the loaded ones ([server/sched.go](https://github.com/ollama/ollama/blob/main/server/sched.go),
  `reloadReason`, main branch read 2026-12-24; Bank's installed version may differ). A load costs 10 to 40 s on the
  8 GB Mac (note in `ada/rag_writer.py`).
- **Change:** both calls now use the same `NUM_CTX` (2048). A look sends at most a 512 px picture.
- **Run (on the Mac, Ollama running):** `python -m tools.time_answers`. It also gives the missing baseline: time to the
  first word, whole answer, cold and warm, and the power source.
- **Prediction (a guess):** with the old setting the answer after a look waits at least 3 s for loading; with the new one
  under 0.5 s. Median time to the first word for a warm question is under 2 s.
- **Pass rule:** all three → HELD. The look results of P-43 must not get worse: rerun its test once if this is kept.

### P-50 Can the tracker keep labels steadier with the same detector? (written 2026-12-24, before any replay)
- **Where it came from:** the remaining flicker is new tags: a part the detector loses for more than 1 s comes back
  under a new name (P-19 to P-22). Two causes the tracker can treat: (1) the detector still sees the part, but under the
  0.4 cut-off; (2) the part returns at the same place and its old tag is gone. Zhang et al. (2021), "ByteTrack"
  ([arXiv 2110.06864](https://arxiv.org/abs/2110.06864)), match weak boxes to existing tracks instead of throwing them
  away. They tested people tracking, not parts.
- **Change (off by default):** `start_conf` 0.4 with boxes down to 0.15: weak boxes may continue a part, never start one.
  `remember_s` 10: a part that returns at the same place within 10 s keeps its tag.
- **Run:** `tools/replay_tracker.py`: commons_s epoch 15 on every second frame of unused Commons bench videos (no bench
  test clip), boxes stored once, then the same boxes through four settings: now, weak, remember, both. Metric: new tags
  per minute (`tools/track_stats.py`), all videos added up.
- **Prediction (a guess):** "both" cuts new tags per minute by at least 40% against "now", without more jumps.
- **Added before any replay (2026-12-24): a simulated test, P-50s.** Wikimedia allows this machine about one download in
  10 minutes, so real videos may not arrive. `tools/shake_test.py` turns the 23 dev pictures into 10 s clips at 15
  frames per second (slow shake, zoom, rotation, light changes, noise, JPEG, and a skin coloured blob crossing once). The
  true boxes move with the picture, so it also gives: tags per true part (1.0 is perfect) and the share of shown boxes
  that are wrong. Prediction (a guess): "both" cuts new tags per minute by at least 40%, and the wrong share rises by at
  most 5 points. It is a simulation: it can rule the idea out, but P-50 is decided on real video.
- **P-50s result (2026-12-24, simulation): MISSED on the 40%, the wrong share held.** 23 clips, 3.8 minutes, commons_s
  epoch 15 (`python -m tools.shake_test`):

  | setting | new tags/min | tags per true part | wrong share of shown | true parts covered |
  |---|---|---|---|---|
  | now | 37.3 | 1.68 | 28.1% | 23.6% |
  | weak 0.15 | 30.0 | 1.38 | 28.4% | 26.1% |
  | remember 10 s | 31.6 | 1.46 | 28.1% | 23.6% |
  | **both** | **28.4** (24% fewer) | **1.33** | 28.4% | 26.1% |

  Where the tags come from ("now", then "both"): first tag of a true part 60, 58; repeated tag of a true part 35, 14;
  box on nothing or too loose 30, 20; wrong kind 17, 16; ignore area 1, 1. So the avoidable repeats fell by 60%, but new
  tags per minute cannot fall below the number of parts seen. Tags per true part is the better number when the truth is
  known. `ada.run --steady` turns both on; off by default until real video decides P-50.
- **Pass rule:** both parts → HELD. Parts shown per frame is reported too: weak boxes can also keep a wrong label alive.

### P-49 Does training at 960 px help when there is enough data? (written 2026-12-24, before any training)
- **Where it came from:** 208 of the 667 bench test parts are under 0.1% of the picture, and commons_s names 2 of them
  right. In P-47 the 960 px arm looked better in the late epochs (24.6% against 22.7% on dev), but both arms overfitted.
  P-38's data is about 40 times larger.
- **Run:** commons3_s960: the same as P-38 (kinds_commons3, YOLO11s, 25 epochs, seed 0, one GPU) except 960 px and batch 8
  (memory). It uses the second GPU of the P-38 session. Scored at 960 px, all checkpoints, on the bench test.
- **Prediction (a guess):** its best checkpoint names at least 3 points more right on the bench test than the best of
  commons3_s.
- **Pass rule:** that → HELD; otherwise MISSED. The mean of epochs 10, 15 and 20 is reported beside the best one, because
  P-47 showed that a single best epoch can be luck. The dev pictures by the 14 dev authors are in kinds_commons3's
  training data, so dev scores of both runs are not a fair test and are used for nothing.

### P-48 Does blending the old and the new weights keep both skills? (written 2026-12-24, before any blend was scored)
- **Where it came from:** P-47 while running: arm A names 74.8% of its 129 training pictures' parts (50.6% before) but
  stays near its start on dev, and jumps between epochs. That is overfitting plus noise. Wortsman et al. (2021), "Robust
  fine-tuning of zero-shot models" ([arXiv 2109.01903](https://arxiv.org/abs/2109.01903)), blend the weights before and
  after fine tuning: (1 - a) x old + a x new. They tested image classifiers (CLIP), not detectors, so this is a lead.
- **Run:** `tools/blend.py`, no training. New = the mean of epochs 7 to 12 of arm A (averaging calms the jumps).
  a = 0.25, 0.5, 0.75 and 1.0, scored on dev at 640 px.
- **Prediction (a guess):** the best blend reaches at least 26% on dev (commons_s 22.3%, mean of epochs 7 to 12 22.7%)
  with at most 0.96 invented per frame (commons_s).
- **Pass rule:** both → HELD. If it holds, that blend is scored once on the bench test; it is not adopted before the Mac
  check that P-47 asks for.
- **Result (2026-12-24): HELD on dev, by one part; no clear gain on the bench test.**

  | a (share of new) | dev named right | dev invented/frame | dev precision |
  |---|---|---|---|
  | 0 (commons_s) | 22.3% | 0.96 | 55.3% |
  | 0.25 | 25.0% | 0.61 | 68.1% |
  | 0.5 | 25.5% | 0.61 | 70.6% |
  | **0.75** | **26.1%** | 0.74 | 69.0% |
  | 1.0 | 24.5% | 0.78 | 63.9% |

  Bench test, scored once (a = 0.75): **24.9%** (166 of 667), 0.93 invented per frame, precision 79.4%.
- **What it means:** every blend names a little more than commons_s on dev and invents less, but 26.1% is 49 of 188 parts
  and 48 would have missed. On the bench test the gain is +2.7 points: resampling whole clips gives an interval from -4.4
  to +12.3, so it may be nothing. Resistors rose from 6 to 29 of 194; LEDs fell from 71 to 61, chips from 6 to 2, and b05
  fell from 22 to 13 of 56. Not adopted.

### P-47 Does more training on only the bench style pictures raise the bench test? (written 2026-12-24, before any training)
- **Where it came from:** P-38 needs a GPU for about 6,200 pictures. The new information in it is small: 68 densely
  labeled pictures (187 resistors; round 1 has 26). Instead of training everything again, start from commons_s epoch 15
  and continue on the Commons pictures alone, which a two core cloud machine can do.
- **Practice set (dev):** 23 of the 68 new pictures, 188 parts, 14 authors chosen by a hash of the name, none of them in
  round 1 or in the training part. Settings and the number of epochs are chosen here, never on the bench test.
  commons_s epoch 15 on it: 22.3% named right at 640 px, 22.9% at 960, 18.1% at 1280.
- **Runs:** `tools/finetune_small.py`, 129 pictures (84 + 45), 12 epochs, seed 0. Arm A at 640 px, arm B at 960 px
  (training and scoring), because parts are small. The better arm and its best epoch on dev are then trained again on all
  152 pictures for that many epochs, and the last checkpoint is scored **once** on the bench test.
- **Prediction (a guess):** (a) the better arm reaches at least 32% on dev; (b) arm B beats arm A on dev by 3 points
  or more; (c) the final model reaches at least 27.2% on the bench test (the P-38 bar).
- **Pass rule:** (c) decides HELD or MISSED; (a) and (b) are reported.
- **Restart (2026-12-24, before any score):** the first start of arm A was stopped after 2 epochs. Ultralytics collects
  gradients up to 64 pictures (`nbs`) before each update, so 129 pictures gave only about 2 updates per epoch. Now one
  update per batch (`nbs` = batch). Settings, prediction and pass rule are otherwise unchanged.
- **Known risk:** training on Commons pictures alone can make the model forget the other photos. That cannot be checked
  here (no ElectroCom61 pictures or old videos on this machine), so the final model is not adopted before Bank scores
  it on the Mac.
- **Result (2026-12-24): MISSED.** Final model (640 px, 3 epochs, 152 pictures) on the bench test, scored once: **25.0%**
  (167 of 667; rule at least 27.2%), 1.81 invented per frame (commons_s 0.55), precision 66.0% (81.8%).

  | dev named right, epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | arm A, 640 px | 21.8 | 19.1 | **31.4** | 19.7 | 18.1 | 20.2 | 23.4 | 22.3 | 25.0 | 19.7 | 23.9 | 21.8 |
  | arm B, 960 px | 17.0 | 17.0 | 23.4 | 22.3 | 18.6 | 21.3 | 18.1 | 26.1 | 29.3 | 22.3 | 25.5 | 26.1 |

  (a) missed: best 31.4%, guess 32%. (b) missed: B's best is 2.1 points below A's.
- **What it means:**
  - **Overfitting.** Arm A went from 50.6% to 74.8% on its own 129 training pictures and stayed at about 22% on dev. The
    dense pictures do teach resistors (bench test 6 to 26 of 194), but 152 pictures alone are too few.
  - **The best epoch was mostly luck.** Epoch 3 stood 10 points above its neighbours, with 3.0 invented boxes per picture.
    A rule that takes the best of 24 tries picks the luckiest one. Next time: average epochs, or require invented per
    frame to stay near the baseline.
  - Resampling the bench test by whole clips puts the gain between -2.4 and +9.3 points. With six clips the test cannot
    confirm a gain of 3 points.
  - Bigger pictures (960 px) looked better in the late epochs (mean of 7 to 12: 24.6% against 22.7%). A lead, not a result.
- **What follows:** P-38 is worth its GPU time: it keeps the same new pictures and adds about 5,400 others, which is the
  usual cure for overfitting. Its rule stays.

### P-46 Is commons_s's 22.2% its best checkpoint on the bench test? (written 2026-12-22, before the run)
- **Where it came from:** K-42 (3). commons_s was scored on the bench test at one checkpoint (epoch 15, chosen on the
  old 9 videos). commons2_s was scored at all six and its best one reported, and P-38 will be too. The best of six
  tries is higher than one try by luck alone, so the comparison leans toward the newer run.
- **Run:** `python -m tools.score_checkpoints runs/commons_s --bench-test data/bench_v1` (no training).
- **Prediction (a guess):** (a) epoch 15 scores 22.2% again; (b) the best of the six is at most 25.2%.
- **Pass rule:** both → HELD; otherwise MISSED (say which).
- **What it decides:** the P-38 pass rule stays at 27.2% whatever comes out. The gain of commons3_s is then reported
  against the best of six of commons_s, not against 22.2%.

### P-38 Do carefully labeled dense Commons pictures raise the bench test? (written 2026-12-19, before any training)
- **Where it came from:** P-37a missed (19.9%, inside the noise). Its 30 pictures were the easy scenes, boxed from
  520 px tiles. Its own conclusion: the next try needs the dense pictures labeled on full-size images.
- **Data:** 68 new checked pictures, all labeled by Claude on full-size pictures and checked drawn back:
  round 2 batches c2fixes_02 and c2fixes_03 (16 + 16 kept; 9 dropped as too dense, blurred or with pasted text) and
  round 3 batches c3fixes_01 to c3fixes_03 (20 + 4 + 12 kept; 8 dropped). The 30 fast pictures of P-37a
  (c2fixes_01) are taken out of `data/commons2/checked.txt`, so they do not train. Built on top of kinds_commons as
  `data/kinds_commons3`; run name commons3_s. Same model and settings as commons_s (YOLO11s, 25 epochs). Check the
  repeat factor in the build command before the run and write it here.
- **Prediction (a guess):** best checkpoint on the locked bench test named right **at least 27.2%** (commons_s 22.2%
  plus 5 points, the noise on 42 frames), with b02 (dense kit boards) above 10%.
- **Pass rule:** at least 27.2% overall → HELD. Score every kept checkpoint once on the bench test, plus the old 9
  videos and ElectroCom61. Report per clip; a gain only on b01 does not count as broad.
- **Status (2026-12-19):** not run. The first try on Kaggle stopped with an error, and the run is set aside until we
  come back to Kaggle. A prediction for P-38 was first written in a patch on 2026-12-18 that never reached the repo
  (git am was blocked); this entry replaces it, and it is still written before any training of this run.
- **Notes added 2026-12-22, before any training; prediction and pass rule unchanged (K-42):**
  - "b02 above 10%" is not a gain: commons_s already has 12.0% there (40 of 332). It is still scored as written, and
    b02 is also reported against 12.0%.
  - 27.2% of 667 parts means at least 182 named right, 34 more than commons_s (148).
  - If the records are right, commons3_s differs from commons_s in two ways: the 68 new pictures, and 84 re-checked
    round 1 pictures in place of the 103 first pass ones. A HELD says the whole new set is better, not that the 68
    pictures did it. Training on the 84 alone (the P-34 setup, never run) would separate the two.

### P-37 Do more bench-style Commons pictures raise the bench test? (written 2026-12-18 before any search)
- **Where it came from:** K-30: 84 checked Commons pictures took the bench test from 7.2% to 22.2%; the model choice
  did not matter (YOLOE 21.4%).
- **Setup:** a second Commons round in `data/commons2` (new numbers), skipping every title of round one and every
  bench test creator (`tools/commons_search.py --skip`, built in). Pick photos of real circuits on a desk
  (breadboard, perfboard, kit boards), label with drafts plus Claude's fixes, Bank spot-checks, only checked pictures
  train. Same model and settings as commons_s (YOLO11s, 25 epochs), built on top of kinds_commons. Target: at least
  150 new checked pictures, so about 230 Commons pictures in all.
- **Prediction (a guess):** best checkpoint on the locked bench test named right **≥ 27.2%** (commons_s 22.2% plus
  5 points, the noise on 42 frames).
- **Pass rule:** ≥ 27.2% → HELD. Score the bench test once per checkpoint kept (milestone), plus the old 9 videos and
  ElectroCom61 as usual. Report per clip; a gain only on b01 does not count as broad.
- **Change before training (2026-12-18, 23:50, before any score):** to run overnight, Claude reviewed round 2 fast and
  kept only the 30 pictures whose parts could all be boxed from the sheets (c2fixes_01); 91 dropped, mostly for many
  small parts. So this run is P-37a: 30 new checked pictures (not 150), repeat 5, on top of kinds_commons as
  kinds_commons2. Prediction and pass rule unchanged (≥ 27.2%); with a fifth of the planned pictures a MISS is the
  likelier outcome, and a gain under 5 points is inside the noise. Boxes were read from 520 px tiles, so they are a
  few % loose; Bank glanced, full spot-check after the run.
- **Result (2026-12-19; commons2_s, YOLO11s, 25 epochs on Kaggle):** best bench test **19.9% at epoch 20** → MISSED
  (rule ≥ 27.2%). Below commons_s epoch 15 (22.2%) but inside the ±5 noise: no measurable effect.

  | checkpoint | bench test | invented/frame | precision | old 9 videos |
  |---|---|---|---|---|
  | epoch0 | 17.1% | 0.88 | 69.9% | 12.5% |
  | epoch5 | 18.1% | 0.81 | 71.2% | 13.6% |
  | epoch10 | 13.6% | 0.79 | 70.0% | 10.2% |
  | epoch15 | 19.2% | 1.10 | 70.3% | 10.8% |
  | epoch20 | 19.9% | 0.69 | 79.2% | 10.6% |
  | best | 19.8% | 0.40 | 82.0% | 11.0% |

  Swings between checkpoints (13.6 to 19.9) are as large as the gap being tested, so 42 frames cannot resolve
  gains under about 5 points.
- **What it means:** 30 simple pictures with loose boxes (read from 520 px tiles) add nothing measurable on top of
  84 carefully checked ones. The fast review kept the easy scenes and dropped the dense ones, which are the scenes the
  model fails on (b02 stays at 6 to 10%). Not a verdict against more Commons pictures: the next try needs the dense
  pictures labeled on full-size images, like the bench test key, and more of them.


### K-30 Bench test v1: sources and frame rule (D57; written 2026-12-18 before any frame was seen)
- **Sources:** 6 Wikimedia Commons clips by 6 creators, listed with license and link in
  `experiments/bench_test_v1/sources.csv`. Kept only if the clip's first frame shows a real circuit being built or
  tested on a desk (breadboard or perfboard), and the creator does not appear anywhere in `data/commons` (train, test
  or candidates) or in the 9 old test videos.
- **Dropped at the creator check:** Klapi, LKorhonen, Matteog2002 (in Commons train) and Will King2013 (in the
  Commons test); Alessandroni and Hashimoto (in Commons data). Dropped on content: Moco Timelapse (blur, person),
  motor test (propeller), bouncing ball (no breadboard), radiation detector (finished kit), H-bridge (no breadboard),
  parking sensor (floor, hand), MOTIONER (drawing, 7 min how-to), Makercafe München (creator in the Commons test).
- **Frame rule:** `python -m tools.bench_frames`: one frame every 2 s from 0 s, at most 10 per clip spread evenly,
  full size, no randomness. Expected about 50 frames (10, 10, 10, 6, 10, 4).
- **After picking:** drop by hand only frames where no part is visible, and list each dropped frame here. Then label
  on full-size frames with no model drafts (D40), Bank checks, lock. Nothing is scored before the lock.
- **Known limits:** small (about 50 frames, noise roughly ±5 points), many LED plus Arduino scenes (easier for
  LEDs and boards), one portrait clip, one 360p clip. A later v2 adds creators if more turn up.
- **This file is a test set:** these videos and frames are never used for training (D25).
- **Picking result (2026-12-18):** b01 10, b02 10, b03 10, b04 6, b05 4, b06 4 frames. b05 gave 4, not 10: OpenCV
  could not seek to 6 of the 10 times in that webm (14, 40, 78, 92, 104, 118 s) and the picker skipped them. Not
  re-picked: the b05 camera never moves, so the missing frames would repeat the same scene.
- **Dropped by hand (no part visible):** b03_candiotti_telepass_000.00 (black frame), b03_candiotti_telepass_018.00
  (blurry toy car on the desk).
- **Answer key:** 42 frames, 667 scored parts plus hidden (ignore) boxes, drawn by Claude on full-size frames with no
  model drafts (bench_fixes_01 to 03). Parts per clip: b01 133, b02 332, b03 41, b04 45, b05 56, b06 60. b02 holds
  half the parts (two dense kit boards), so per-clip lines are printed too. Hidden: banana posts (b01), blurry
  clusters and a printed kit photo (b02), a video inset of the LCD (b03), an out-of-focus frame except its lit LED
  (b04), the RCA jack (b05). Mappings follow ElectroCom61: LCD and sonar = board/module, servo = motor, perfboard =
  board/module. Waiting for Bank's check before lock.
- **Guess (written 2026-12-18 before any score):** `--bench-test data/bench_v1`, scored once each: YOLOE epoch 0,
  commons_s epoch 15, pilot_all epoch 10. Named right between 8% and 20% for all three (clear desk scenes help, but
  b02's many small kit parts pull it down); the three within ±5 points of each other (small set, noise about ±5).
  b01 and b04 (big LEDs on a plain breadboard) score higher than b02 for every model.
- **Lock:** the key was scored before Bank's review, so it is locked as it stands; any wrong box found later is listed
  here as a known flaw, never fixed.
- **Result (2026-12-18, `--bench-test data/bench_v1`):**

  | checkpoint | training data | bench test named right | invented/frame | precision | old 9 videos |
  |---|---|---|---|---|---|
  | YOLOE epoch 0 | kinds_commons | 21.4% | 0.40 | 82.2% | 13.6% |
  | commons_s epoch 15 | kinds_commons | 22.2% | 0.55 | 81.8% | 11.2% |
  | pilot_all epoch 10 | no Commons pictures | 7.2% | 0.69 | 54.5% | 9.1% |

  Per clip, commons_s vs pilot_all: b01 53.4 vs 8.3, b02 12.0 vs 6.9, b03 14.6 vs 0.0, b04 8.9 vs 13.3,
  b05 39.3 vs 7.1, b06 8.3 vs 6.7.
- **Guess:** MISSED on all three parts. Range 8 to 20%: two models above, one below. Within ±5 of each other: no, a
  15 point spread. b01 and b04 above b02: b04 is below b02 for YOLOE and commons_s.
- **What it means:** the 84 checked Commons pictures (P-33) triple the score on bench work (7.2% to 22.2%, better on
  5 of 6 clips) while they barely moved the old 9-video test (9.1% to 11.2%). The old test hid this. Training
  pictures that look like bench work are the lever; the model choice (YOLOE vs YOLO11s) is not (21.4 vs 22.2).
  The Commons creators were checked to be different from the bench test creators, so this is not leakage.
- **Next:** P-37, more checked bench-style Commons pictures, predicted to raise the bench test further.

### K-29 Interim bench-frame score (D57; guess held)
- **Rule (written 2026-12-18 before scoring):** only key frames of the 9 videos whose parts include a breadboard.
  Score once each: YOLOE epoch 0 (P-36 best), commons_s epoch 15 (P-33 best), pilot_all epoch 10 (reference).
- **Guess:** named right on bench frames within ±3 points of each model's all-frame score (the bench frames are
  still the same few creators, low resolution, hands).
- **Result (2026-12-18, `--crop-bars --bench-frames`, 56 frames, 359 parts):**

  | checkpoint | all 9 videos | bench frames | difference | invented/frame | precision |
  |---|---|---|---|---|---|
  | YOLOE epoch 0 | 12.6% | 15.6% | +3.0 | 0.98 | 46.3% |
  | commons_s epoch 15 | 11.2% | 13.4% | +2.2 | 0.52 | 52.2% |
  | pilot_all epoch 10 | 11.0% | 13.4% | +2.4 | 0.82 | 49.0% |

  Guess held (within ±3, YOLOE at the edge). Bench frames are a little easier for every model; the order is the
  same. Small sample (56 frames from the same few creators), so noise is wider than K-26's ±3.
- **What follows:** the real D57 test from CC bench videos by new creators.

### P-36 Does fine-tuned YOLOE-26s beat YOLO11s on our videos? (MISSED; Kaggle run `yoloe_s`; D56)
- **Where it came from:** P-35: zero-shot YOLOE finds parts (58 to 74% found on ElectroCom61) but does not know
  our names. Fine-tuning keeps its broad pretraining and teaches the names from our labels.
- **Setup:** YOLOE-26s (box-only yaml, converted seg numbers, seg-only parts dropped), every layer trained with
  Ultralytics' YOLOEPETrainer; data = the P-34 build (kinds_paste + 84 re-checked Commons pictures x5); 25 epochs,
  seed 0, one T4, batch 16, checkpoints every 5 epochs, scored with `score_checkpoints.py` (`--crop-bars`, conf 0.25).
- **Baseline:** P-33's best (commons_s epoch 15, 11.2%). P-34 was not run, so the labels also differ slightly
  (84 re-checked vs 103 first-pass Commons pictures, about 7% of train): a gain under 3 points cannot be credited
  to the model alone.
- **Prediction (a guess, written 2026-12-18 before any run):** best video checkpoint named right **≥ 14.2%**
  (P-33 best + 3 points, K-26 noise).
- **Pass rule:** ≥ 14.2% at any checkpoint → HELD. Also report invented per frame, precision, per kind, and the
  best checkpoint once on the locked Commons test (K-28).
- **Result (2026-12-18; trained about 2.4 h on one T4; final valid mAP50 0.934):** best **12.6% at epoch 0**
  (MISSED: rule ≥ 14.2%; +1.4 over P-33's 11.2%, inside K-26 noise).

  | checkpoint | YOLOE named right | YOLO11s P-33 | YOLOE invented/frame | YOLOE precision |
  |---|---|---|---|---|
  | epoch0 | 12.6% | 8.4% | 0.61 | 37.4% |
  | epoch5 | 11.0% | 8.2% | 0.50 | 42.1% |
  | epoch10 | 9.9% | 11.0% | 0.43 | 44.2% |
  | epoch15 | 10.2% | 11.2% | 0.31 | 48.7% |
  | epoch20 | 9.7% | 10.8% | 0.24 | 52.0% |
  | best.pt | 10.2% | 9.1% | 0.31 | 48.7% |

- **What it shows:** video named right is highest after one epoch and falls as training goes on, while the
  photo-style valid score rises to 0.934: more fitting to our training photos means less transfer to bench video.
  False boxes fall steadily. Model size (P-32), label clean-up (P-33), broad pretraining (P-35, P-36) all land at
  10 to 12%: **the training data is the ceiling**, not the model.
- **Raised:** (1) training frames that look like the test videos (own recordings, reopening D43, or licensed bench
  videos by other creators); (2) a video-style validation set to pick checkpoints by video, not photos.
  Commons test score for the best checkpoint still to run.

### P-35 Does a zero-shot open-vocabulary model (YOLOE-26s) beat our trained models? (HELD; D56)
- **Where it came from:** P-33 missed (best 11.2%); every closed-set model so far sits at 7 to 11% on our 9 videos.
  YOLOE learned from far broader image and text data and names classes from words, with no training on ours.
- **Setup:** official YOLOE-26s weights through the D42/D56 conversion; `tools/yoloe_zero.py` sets our 15 component
  kinds with the fixed prompts in that file (for example chip = "integrated circuit chip", board/module = "circuit
  board"); no training at all. Scored with `tools/score_detections.py --crop-bars` on the 9 videos, conf 0.25
  (headline) and conf 0.10 (also reported, since open-vocabulary scores run lower). Commons test not used (milestones only).
- **Prediction (a guess, written 2026-12-18 before any run):** named right **≤ 11.0%** at conf 0.25: broad
  pretraining knows "breadboard" and "circuit board" but is weak on small, specific parts at video distance.
- **Pass rule:** ≤ 11.0% → HELD. Also report invented per frame, precision and named right per kind.
- **What follows either way:** fine-tuning YOLOE-26s on the P-34 data is the real test of broad pretraining (P-36,
  written after P-34 and P-35 are scored).
- **Result (2026-12-18, Mac, `--crop-bars`):** named right on the 9 videos **2.4%** at conf 0.25 (HELD: rule ≤ 11.0%),
  5.4% at conf 0.10. Invented per frame 0.55 / 2.14; precision 10.4% / 6.7%.

  | | conf 0.25 | conf 0.10 |
  |---|---|---|
  | ElectroCom61 test: named right / found | 4.7% / 58.0% | 6.1% / 74.4% |
  | 9 videos: named right / found | 2.4% / 7.6% | 5.4% / 19.7% |
  | 9 videos: invented per frame | 0.55 | 2.14 |

  Per kind at conf 0.10: battery 53.8%, board/module 11.4%, breadboard 8.9%, LED 4.4%, resistor and chip 0%
  (71 invented resistors, 100 invented inductors). Top confusions: breadboard → inductor 22, board/module → resistor 12.
  By size at conf 0.10: large video parts 21.6%, tiny and small 1.4 to 1.5%.
- **What it shows:** broad pretraining finds objects (58 to 74% found on ElectroCom61) but does not know our part
  names: it names right only 5 to 6% even on the clean dataset photos, where our trained models reach 92 to 94%.
  Familiar, large things (battery, board) do best; small specific parts score 0.
- **Raised:** fine-tuning keeps the finding and teaches the names. P-36: fine-tune YOLOE-26s on the P-34 data
  (to be written after P-34 is scored).

### K-28 Commons test answer key locked (2026-12-18)
- 63 Commons TEST pictures (authors not in train, D55). 32 dropped (near-duplicate video frames, clutter, dark or
  blurry, a printed diagram); **31 kept, 185 boxes**, drawn by Claude on full-size pictures with no model drafts
  (test_fixes_03a/03b, every box drawn back over the picture), checked by Bank. Earlier tries (test_fixes_01/02)
  were drawn on thumbnails and kept old model drafts; replaced (see Mistakes).
- **Content:** mostly Arduino boards (board, chip, capacitor, crystal as `other`); only about 8 pictures show
  breadboard circuits, so this test mainly measures boards and their parts, not bench circuits.
- Scored with `tools/score_detections.py --commons-test data/commons/test`, **only at milestones**.

### P-34 Do re-checked Commons labels help more than the first pass? (NOT RUN: Bank chose YOLOE first, 2026-12-18)
- **Where it came from:** Bank's spot-check of 10 review pictures (2026-12-18) found missing parts in both
  Claude's new batches and the earlier ones (see P-33). All Commons train pictures were then re-checked:
  fixes_06 (spot-check findings), fixes_07 (drop all c0023 frames), fixes_08 (the 53 earlier pictures: 12 dropped,
  including all six c0022 frames; 14 Arduino close-ups completed with chip, capacitors and crystal).
  Result: **84 kept** of 147, `--repeat commons=5`. Rule now: a picture is kept only if every visible part that is
  big enough to box is boxed; otherwise it is dropped; at most 2 frames per video.
- **Setup:** exactly as P-33 (YOLO11s, kinds_paste base, 25 epochs, seed 0, 2x T4); only the Commons labels change.
  Built 2026-12-18: train 5430 base + 420 Commons copies (1900 boxes; P-33 had 515 copies, 2400 boxes), valid 356,
  test not packed; packed as ada_cloud_p34.zip (951 MB). Kaggle run name `commons_s2`.
- **Written before the P-33 score was seen.**
- **Prediction (a guess):** best video checkpoint named right (a) **≥ 12.5%**, and (b) **at least 3 points above
  P-33's best** (K-26 noise is about ±3, so a smaller difference says nothing about the label clean-up).
- **Pass rule:** both → HELD. If only (a) holds, the Commons data helps but the clean-up effect is not shown.
- **Also reported (secondary, not part of the pass rule; added 2026-12-18 before any score):** the best video
  checkpoint scored once on the locked Commons test (K-28), named right and invented per frame.
- **Result:** not run yet

### P-33 Do 103 labeled Commons photos (many authors) help? (open; Kaggle run `commons_s`)
- **Setup:** as pilot_all (YOLO11s, kinds_paste data, 25 epochs, seed 0, 2x T4) plus every Commons TRAIN picture
  that passed review (fixes_01 to fixes_05: 103 kept, 44 dropped, of 147; CC BY / BY-SA / CC0), `--repeat commons=5`.
  Built with `build_train_set.py data/kinds_commons --base data/kinds_paste` (2026-12-18): train 5430 base + 515
  Commons copies (2400 boxes), valid 356, test not packed. Count corrected from 37 before the run.
  Drafts by pilot_all epoch 10. fixes_04 and fixes_05 (88 pictures): every kept box redrawn by Claude as fractions
  (`addf`), drawn back over the pictures and checked; dropped: dense breadboards (a half-labeled picture teaches
  "background"), dark or blurry shots, and near-duplicate video frames (at most 2 per video). Not yet spot-checked by Bank.
- **Known label flaws, written down after the run started and before any score (2026-12-18):** Bank spot-checked
  10 review pictures. In fixes_04/05: c0120 missed an ATmega chip, c0057_f0/f3 missed a buzzer and cut the Arduino
  box short, c0082 has unlabeled chip, capacitors, resistor and transistor. In fixes_01 to 03: all six c0023 frames
  were redrawn but have no resistor boxes although about 10 resistors are visible in each, and all six frames of
  that one video were kept (30 copies with repeat 5). So this run trains on Commons labels with some missing parts,
  mostly resistors, the kind Ada finds worst. If P-33 misses, label gaps are one possible reason, not an excuse:
  the result stands as scored. Fixes follow in fixes_06/07 and a re-check of fixes_01 to 03; a second run gets its
  own prediction (P-34).
- **Prediction (a guess):** best video checkpoint named right **≥ 12.5%** (pilot_all best 11.0%). K-26 noise is
  about ±3 points, so a smaller gain will not count.
- **Pass rule:** ≥ 12.5% at any checkpoint → HELD.
- **Also reported (secondary, not part of the pass rule; added 2026-12-18 before any score):** the best video
  checkpoint scored once on the locked Commons test (K-28), named right and invented per frame.
- **Result:** not run yet. First try (Kaggle, 2026-12-17) stopped at once: the uploaded dataset held only
  kinds_bench2 and kinds_paste, and no command existed to build kinds_commons. Fixed: `build_train_set.py`
  now takes `--base` and keeps only pictures in checked.txt (see Mistakes).

### K-27 Handoff state (2026-12-16 evening)
- Commons: 176 files fetched (`tools/commons_search.py`), split by author (`tools/commons_prep.py`, test locked,
  never trained on). Train pictures drafted (`tools/prelabel.py draft`); 37 checked via fixes_01/02, the rest
  unchecked. Continue: send review pictures 20 at a time, write fixes_NN.txt, apply with `prelabel.py fix`.
- Test split of Commons still unlabeled; label it once, then score only at milestones.

### P-32 Pilot: does "everything" beat the baseline? (MISSED on (a); (b) held)
- **Setup:** two 25-epoch runs on a Kaggle T4, seed 0, checkpoints every 5 epochs, all scored on our 9 videos
  with `--crop-bars`. **pilot_base:** YOLO11n, kinds_bench2 data (bench 5x, Zarina 5x, screens). **pilot_all:**
  YOLO11s (official weights through the D42 conversion), kinds_paste data (same plus 2000 paste pictures).
  Two things change at once (model size and paste), on purpose: the goal is the best model (Bank).
- **Prediction (a guess):** at its best checkpoint, pilot_all named right **≥ pilot_base + 2 points**, and
  invented per frame **≤ pilot_base**.
- **Pass rule:** both → HELD → full run of the "everything" setup. Otherwise rethink before spending GPU hours.
- **Result (2026-12-16, Kaggle version 1, 1 h 56 min on 2x T4):** score_checkpoints, `--crop-bars`, conf 0.25:

  | checkpoint | base named right | base invented/frame | base precision | all named right | all invented/frame | all precision |
  |---|---|---|---|---|---|---|
  | epoch0 | 8.6% | 1.17 | 18.3% | 7.8% | 0.37 | 33.6% |
  | epoch5 | 7.8% | 1.67 | 13.6% | 9.3% | 0.58 | 32.7% |
  | epoch10 | 9.5% | 0.72 | 30.2% | **11.0%** | 0.45 | 44.0% |
  | epoch15 | **9.7%** | 0.67 | 31.7% | 9.5% | 0.56 | 35.4% |
  | epoch20 | 6.7% | 0.50 | 30.0% | 8.6% | 0.37 | 43.8% |
  | best.pt | 8.4% | 0.44 | 38.8% | 8.6% | 0.61 | 31.9% |

  Best video checkpoint: all 11.0% vs base 9.7% = **+1.3 points** (rule +2: MISSED); invented 0.45 vs 0.67
  (held). best.pt (picked on ElectroCom61 valid): 8.6% vs 8.4%.
- **What it shows (K-26):** named right moves 1.5 to 3 points between checkpoints of the SAME run (base 9.7% →
  6.7% from epoch 15 to 20), so differences under about 3 points are noise on these 538 parts. Every model so
  far sits at about 7 to 11%. best.pt is chosen on ElectroCom61, which does not track video. Bigger model +
  paste + more bench data did not lift the ceiling. Training speed on a T4: YOLO11n 35 min, YOLO11s 1 h 55 min
  for 25 epochs. Inference on a T4: 5.0 ms (n) vs 12.6 ms (s) per image.
- (kinds_bench2 on the Mac was stopped; P-28 and P-31 were folded into this pilot.)

### P-31 Do copy-paste pictures close the gap? (open; run `kinds_paste`, after kinds_bench2)
- **Where it came from:** P-30: same model 95 to 99% precise on dataset photos, 48 to 70% on video; real bench
  pictures are the only thing that clearly helped (P-26), and labeled ones are scarce (K-25).
- **Change:** `tools/make_paste.py` cuts parts from the ElectroCom61 TRAIN split (never test), shrinks them to
  0.08 to 1.2% of the frame (boards 1 to 6%), softens them (blur, brightness, feathered edges, downscale, JPEG
  quality 35 to 85) and pastes 3 to 8 per picture onto bench_ready and zarina_fixed backgrounds that have at least one box
  (84 real bench scenes), never over their own boxes. (First version also used screens as backgrounds and
  larger sizes; the check sheet showed parts pasted onto code and web pages, undoing P-24, so changed.) 2000 pictures, seed 0, added to the kinds_bench2 data. Everything else the same.
- **Prediction (a guess), vs kinds_bench2, `--crop-bars`:** named right **+3 points or more** (all videos), and
  envelope precision at conf 0.25 **+10 points or more** (P-30 setup).
- **Pass rule:** both → HELD. One seed. Risk: the model learns "pasted patch" cues instead of parts.
- **Result:** not run yet

### P-30 How accurate is Ada inside a stated operating envelope? (MISSED on (a); (b) held)
- **Where it came from:** Bank's target of 90 to 98%. The headline score counts every part, including 8 to
  12 px LEDs nobody can judge. Real products (surgical ones too) are validated inside a stated envelope.
- **Envelope (fixed before scoring):** key parts at least **20 px** on their short side; kinds **board/module,
  breadboard, resistor, LED, switch, chip**; everything else becomes "ignore". New measure: **precision** =
  named right / boxes Ada shows (outside ignore areas). Scorer `--min-px 20 --kinds ...`; confidence swept
  0.25, 0.4, 0.6, 0.8 to trade coverage for precision.
- **Prediction (a guess), kinds_bench, `--crop-bars`:** at conf 0.25, precision **≤ 40%**; no confidence
  reaches **90%** precision with named right (coverage) above 10%.
- **Pass rule:** both → HELD.
- **Result (2026-12-16), 9 videos, 332 parts in the envelope:**

  | conf | named right (coverage) | precision | invented/frame | ElectroCom61 precision |
  |---|---|---|---|---|
  | 0.25 | 10.8% | 48.0% | 0.25 | 94.9% |
  | 0.4 | 9.9% | 54.1% | 0.18 | 97.2% |
  | 0.6 | 7.5% | 59.5% | 0.10 | 98.5% |
  | 0.8 | 2.1% | 70.0% | 0.02 | 98.6% |

  (a) precision at 0.25 is 48.0%, above my ≤ 40% guess: MISSED. (b) no threshold reaches 90% with coverage
  above 10%: HELD (best 70.0% at 2.1% coverage, 7 of 332 parts).
- **What it shows:** removing tiny parts and rare kinds lifts named right only 7.1% → 10.8%; the gap is not
  mainly tiny parts. On ElectroCom61 the same model is 95 to 99% precise. Raising confidence buys precision on
  video only slowly. Bank: no cloud model API; the goal is to learn, so the path is better training data and
  methods (2026-12-16).

### K-25 Public breadboard datasets: scene style is rare, and labels often incomplete (2026-12-16)
- Checked with `tools/label_sheet.py` (each dataset's own boxes drawn on 16 random pictures), all CC BY 4.0:
  - **LAST** (ENSAM, 1139 incl. augmented copies): only wires are boxed; breadboards (boxed in 1 of 16) and
    resistors (visible in most) are unboxed. Training would teach "breadboard and resistor = background". Rejected.
  - **Trainable IoT** (FA23AI02, 3046): mostly single parts and web photos with heavy noise and grayscale
    augmentation; some labels wrong (a row of resistors boxed as Ultrasonic_Sensor, an ultrasonic sensor as
    Potentiometer, a UNO_R3 box over empty table). Out of domain and noisy. Rejected.
  - **breadboard** (Zarina, 57): real desk photos at an angle, blur, hands, keyboard and mouse; small LEDs,
    push buttons and capacitors boxed well. But breadboard boxes cover only part of the breadboard. Usable after
    redrawing the breadboard boxes.
  - Electronic Parts, Detector de Componentes, deteccion de componentes: single parts on plain backgrounds
    (screenshots), not downloaded.
- **What it shows:** most public data is ElectroCom61-like; bench-scene data with complete labels is rare.

### P-28 Does more bench-style data help further? (open; run `kinds_bench2`)
- **Setup:** as kinds_bench, but the bench folder now has **65 frames** (Ben Heck Show 55: 27, 61: 23, 74: 15;
  all CC BY-NC-SA 3.0, one creator), still `--repeat bench=5`. Episodes 61 and 74 add breadboard LED and
  push-button circuits and Arduino-class boards, plus 24 real-screen, whiteboard, scope and schematic negatives.
  Labeling rule refined: on-board parts boxed when clearly visible and not tiny; a joystick is "other".
  **Also added: Zarina breadboard set** (CC BY 4.0, 56 desk photos, breadboard boxes redrawn by Claude, K-25),
  `--repeat zarina=5`. Bench frames and Zarina are added together, so their effects cannot be separated.
- **Prediction (a guess):** against kinds_bench (scored with `--crop-bars`): named right 7.1% → **≥ 8.0%**,
  invented per frame **≤ 0.39**, and at least **3 of the 16 falcon_pushbutton switches** named right (now 0).
- **Pass rule:** all three → HELD. One seed; same creator as before, so a gain may partly be "Ben's bench".
- **Result:** not run yet

### P-27 Do tiles make small parts findable? (MISSED on (a); (b) held)
- **Where it came from:** P-12: video parts have a median size of 0.40% of the frame against 3.43% in
  ElectroCom61; tiny and small parts get 0 to 2% named right. P-14 (1280 px input) made things worse, but
  that changed the input size the model sees; tiles keep 640 px per tile and enlarge the parts instead.
- **Change:** no training. kinds_screens weights, conf 0.25, `--crop-bars`, plus `--tiles N`: the whole frame
  and N x N tiles overlapping by 20%; tile boxes touching an inner tile edge dropped; same-kind duplicates
  (IoU >= 0.5) merged (`ada/tiles.py`). N = 3 makes parts about 2.6x wider (median about 2.7% of a tile).
  Sanity check first: `--tiles 1` must equal the bars4 run.
- **Prediction (a guess), N = 3:** named right 6.5% → **≥ 10%**, and invented per frame **≤ 1.0** (from 0.48;
  more looks means more chances to invent). N = 2 reported too, no prediction.
- **Pass rule:** both → HELD. Speed not tested here: 10 detector calls per frame is far too slow for live use
  as is.
- **Result (2026-12-15):** sanity check `--tiles 1` = bars4 on every line. N = 3: named right 6.5% → **7.2%**
  (rule ≥ 10%: MISSED); invented per frame 0.48 → **0.91** (rule ≤ 1.0: held). N = 2: 7.2%, 0.88.
  By size, N = 3: small 2.0% → 3.0%, medium 0.8% → 2.5%, tiny 0% → 0%. Invented board/module 45 → 77,
  capacitor 3 → 15. ElectroCom61 test 92.2% → 90.8%.
- **What it shows (K-23):** making parts 2.6x bigger barely helps. Together with P-12(b) (medium-sized video
  parts 0.8% against 94% in ElectroCom61), size is not the main reason: video parts look different (angle,
  light, compression, in circuit). Not adopted: twice the false boxes and 10 detector calls per frame for 0.7
  points. LED (114 parts) and switch (98) are 0% named right with 0 invented: 40% of all video parts.
- **Where those are (K-24, answer key counts):** LEDs: 95 of 114 in the two MIT videos (68 in mit_sp2, 27 in
  mit_sp3), many about 8 to 12 px across in 640x360 video, near the detector's 8 px finest grid. Switches: 95 of
  98 in mit_sp3 (50), bigclive_20181108 (29) and falcon_pushbutton (16). The falcon pushbuttons are ordinary
  tactile buttons at a normal size, so they are a fair target; the MIT LEDs mostly are not. Also seen: the whole
  laptop in mit_sp3 boxed as board/module (0.56, 0.39), a false alarm our flat screens do not cover.

### P-26 Do 27 labeled bench frames cut false board boxes? (HELD)
- **Setup:** as kinds_screens (pretrained, 17 kinds, 150 epochs, seed 0, same data, 300 screens) **plus 27
  Ben Heck Show 55 frames** (CC BY-NC-SA 3.0; 21 with parts, 6 "nothing here"), drafted by Claude, checked by
  Bank. Labeling rule: whole boards and large chips boxed; tiny parts soldered on boards not boxed (as in
  ElectroCom61 modules); unclear loose parts = "other". Scored with `--crop-bars`.
- **Prediction (a guess):** invented board/module boxes 45 → **≤ 30**, and named right **≥ 6.5%** (no drop).
- **Pass rule:** both → HELD. 27 frames against about 2,500 training images is small, so a null result is
  plausible; one seed. Run used `--repeat bench=5` (135 training images, 640 boxes).
- **Result (2026-12-15):** invented board/module **45 → 26** (held), named right **6.5% → 7.1%** (held), invented
  per frame 0.48 → 0.39. ElectroCom61 test 93.9%, valid mAP50 0.929; valid switch recall 0.59 → 0.75, but
  switches on video still 0%. The three bigclive (repair) videos fell: 4.3% → 1.4% named right, which is 4 of
  139 parts (bigclive_20190203 has only 1 part). Tutorials rose 7.1% → 8.5%. One seed each.
- **What it shows:** 27 real bench frames (5x) cut false board boxes by 42% with no loss overall. The
  gains are in bench videos like the training frames; the teardown videos did not benefit.

### P-25 Are the black side bars the "breadboards"? (MISSED narrowly on (a); (b) held)
- **Where it came from:** in all 4 drawn falcon_pushbutton frames (kinds_screens), the black bars left and
  right of the 4:3 picture were boxed as "breadboard" (conf 0.28 to 0.45), one or two per frame.
- **Change:** detect only inside the black bars (`ada/bars.py`, scorer `--crop-bars`); same weights
  (kinds_screens), same conf 0.25. No training.
- **Prediction (a guess):** invented per frame 0.67 → **≤ 0.45**, and named right stays within 1 point of 6.5%.
- **Pass rule:** both → HELD. Also report invented breadboards (42) and which videos changed.
- **Result (2026-12-15):** invented per frame 0.67 → **0.48** (rule ≤ 0.45: MISSED by 0.03); named right
  6.5% → 6.5% (held). Only falcon_pushbutton changed: 2.17 → 0.56 invented per frame; invented breadboards
  42 → 12. No other video has bars, so nothing else moved. Compared with kinds_mix: 1.05 → 0.48 (down 54%).
- **What it shows:** the bars were the single biggest false-box source in falcon_pushbutton. My guess that
  other videos also had bars was wrong. Kept (D52): Ada crops bars by default; `content_box` samples every
  4th pixel (33 ms → 3.6 ms per 1280x720 frame, measured here, not yet on the Mac).

### P-24 Do "nothing here" screens cut false boxes? (MISSED, both parts)
- **Setup:** as kinds_mix (pretrained, 17 kinds, 150 epochs, batch 8, 640 px, seed 0, same data) **plus 300
  generated screens** (`tools/make_screens.py`, seed 0) with empty labels. Only the screens change.
- **Prediction (a guess):** on our 9 videos (scorer, conf 0.25): invented per frame falls by **at least 40%**
  (kinds_mix 1.05 → ≤ 0.63), and named right stays **≥ 7.0%** (kinds_mix 8.0%).
- **Pass rule:** both → HELD; otherwise MISSED (say which). Also report falcon_pushbutton invented per frame.
- **Result:** not run yet

### P-04 How much does leakage inflate the score? (open; scored at M3)
- **Prediction:** the same trained detector scores higher on ElectroCom61's official test split
  than on our group-split test set.
- **Pass rule:** "named right" on the official test split is at least 5 points higher.
- **Result:** not run yet

### P-05 Where does the time per frame go? (open; scored in M1 task 8)
- **Prediction:** on the Mac, with `IMG_0338.MOV` (1080 × 1920, 60 fps) and the fake detector,
  reading (decode) plus preprocessing (resize, steadiness, sharpness) take most of each frame.
- **Pass rule:** median `read` + median `pre` ≥ 50% of median `total`.
- **Where the idea came from:** a workspace run on a made-up 1080 × 1920, 60 fps clip gave
  read 4.9 + pre 10.0 of 16.7 ms total (89%). Different machine and a simple synthetic picture,
  so it is only a hint.
- **Result (2026-11-25, Mac, `IMG_0338.MOV`, 202 frames): HELD.**

  *Table P-05. Median milliseconds per stage, fake detector.*
  | read | pre | detect | track | draw | encode | send | total |
  |---|---|---|---|---|---|---|---|
  | 2.12 | **15.39** | 0.00 | 0.02 | 0.36 | 2.60 | 0.03 | 20.62 |

  read + pre = 17.51 of 20.62 ms = **85%** (rule: ≥ 50%).
- **Shows:** preprocessing alone is **75%** of the frame. Reading (decoding) is cheap on the Mac
  (2.1 ms, vs 4.9 in the workspace), so the prediction held for a different reason than the hint
  suggested. 20.6 ms per frame ≈ 48 fps capacity, close to the 46 fps actually delivered
  (202 frames in 4.35 s).
- **Does not show:** which part of preprocessing costs the time (resize, steadiness or the
  sharpness filter); one clip, one run.
- **Raised:** split `pre` into its three parts in the log (cheap to add) before deciding anything;
  speed-ups wait for M5, where the detector's real cost will dominate.

### P-06 Which part of preprocessing is slow? (open; scored in M1 task 9)
- **Prediction:** on the Mac with `IMG_0338.MOV`, `resize` (shrinking 1080 × 1920 to 640 wide)
  is the largest of the three preprocessing parts.
- **Pass rule:** median `resize` > median `steady` and > median `sharp`.
- **Where the idea came from:** workspace run on a synthetic clip of the same size: resize 6.5,
  steady 0.9, sharp 3.7 ms. Different machine and a plain picture, so only a hint.
- **Result (2026-11-25, Mac, `IMG_0338.MOV`, 204 frames processed, 57 of 261 dropped): HELD.**

  *Table P-06. Median ms per preprocessing part.*
  | resize | steady | sharp | pre total |
  |---|---|---|---|
  | **7.78** | 4.34 | 3.23 | 15.47 |

- **Shows:** resize is the largest part (half of preprocessing). Surprise: `steady` takes 4.3 ms
  on the Mac vs 0.9 in the workspace, so the hint got the order right but not the sizes.
- **Does not show:** why `steady` is slower on the Mac (it shrinks the frame again to 64 × 48 and
  compares; the second shrink from an already-resized frame may be the cost). One run.
- **Raised (for M5):** shrink once and reuse the small copy; compute sharpness on a smaller image.
  Not now: the real detector will change the budget.

## Mistakes

- 2026-12-18: the first Commons test key was drawn on 520 px sheet thumbnails and added boxes without clearing
  the old model drafts, so the key mixed Claude's boxes with model guesses and missed or misplaced resistors.
  Bank caught it. Redrawn on full-size pictures, clearing first. Lesson: an answer key starts from a clean picture
  at full size, never from drafts or thumbnails.
- 2026-12-17: the commons_s run was started before kinds_commons was built and packed, and
  `build_train_set.py --ready` would have used every Commons draft, checked or not. The notebook cell also went
  on to zip after training failed. Fixes: `--base` plus checked.txt filtering, and the cell now stops if the
  data file is missing or training fails. Lesson: list the data sets in the zip before uploading.
- 2026-12-13: P-19 measured steadiness with two counts the new tracker satisfies by construction (jumps,
  blinks), so HELD said nothing. Lesson: before a run, ask "could this method fail this test?". and corrections
- 2026-11-23: I drafted the P-02 script before planning was finished, although Bank asked
  for design before any code. The script is kept but not run until planning is done.
- 2026-11-23: my first unzip commands used a `<zip-name>` placeholder and `#` comment lines;
  zsh doesn't treat pasted `#` lines as comments, so they failed. Fixed with placeholder-free
  commands. Rule from now on: no placeholders or comments inside commands to paste.

## Next steps
Next session:
1. Big Clive videos: paste `skim_videos` table, set bench stretches, add rows to `videos.csv`
   (repair, locked), pick frames, Bank labels (no drafts, D35/D39). Add exit sign when downloaded.
3. Later: D34 self-check on 3 `mit_sp3` frames.

Anytime: paste notes on L-01 / L-02 (data splits, leakage) for LEARNING.md.
