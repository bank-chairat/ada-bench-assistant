# Ada: plan

One-page plan for the whole project. Details and reasons: [DESIGN.md](DESIGN.md).
What we checked and found: [PROGRESS.md](PROGRESS.md). What I'm learning: [LEARNING.md](LEARNING.md).

Last updated: 2026-11-25

## In one sentence
A bench video plays as if live; Ada puts steady labels on the electronic parts she
recognizes (`R1 · resistor`, `U1 · chip`) and says "unknown" for the ones she doesn't.
Question answering from datasheets comes later.

## Goal
A **demo for applications**: a short video, a clean repo, and a README with measured scores.
Built so a later **study** (Ada vs a general AI model) can use the same tests.

## Rules for the work
- No claims without our own measurement or a source we opened.
- Prediction + pass rule written **before** each run; scored held / missed; misses kept.
- Small classes, each with a fake version; everything logged; a separate scorer grades.
- Outside code: well-known packages from pip/Homebrew only, pinned in `requirements.txt`.
- Ada is released under AGPL-3.0 (required by the detector, D27).
  Nothing from inside downloads; no pickles from others.
- Bank runs every command and pushes to GitHub himself.

## Phases
| Phase | What | Status |
|---|---|---|
| 0 | **Plan** (design, data, tests, milestones) | ✅ done 2026-11-25 |
| 1 | **Build the seeing** (M1 to M6) | 🟨 M1 ✅ 2026-11-25, M2 ✅ 2026-12-11, M3 ✅ 2026-12-12, M4 🟨 2026-12-14 |
| 2 | **Write-up + demo** | ⬜ |
| Later | Question answering, live camera, own recordings, study vs general AI | ⬜ |

## Phase 0: what's left to plan
| # | Topic | Status |
|---|---|---|
| 1 | Test videos (types, count, dev/locked) | ✅ D22, D23 |
| 2 | M1 tasks | ✅ draft; display = browser page with WebSocket (D24) |
| 3 | Repo layout | ✅ D26 (`~/Desktop/ada-bench-assistant`) |
| 4 | Detector | ✅ Ultralytics YOLO, Ada under AGPL-3.0 (D27); train on Mac, Colab fallback (D28) |
| 5 | README structure | ✅ skeleton README.md: 8 Parts, planned tables and figures (D29) |
| 6 | Timeline | ✅ no deadline; session-sized tasks and showable checkpoints (D30) |
| 7 | Where test videos come from | ✅ download-allowed sources or creator permission (D25) |

## Pace
No deadline: Bank works on Ada when he feels like it (D30). So the plan is built to be easy
to pick up and put down:
- **Session-sized tasks.** Every task is small enough for one sitting (about 1 to 2 hours).
- **Pick-up card.** The top of PROGRESS.md always says where things stand and the very next task.
- **Showable checkpoints.** Ada is worth showing at these points, even if work stops there:

| After | What you can show |
|---|---|
| M1 | The Ada page playing a video under live rules, with timing per stage |
| M3 | Real labels on bench video, with honest scores per video type |
| M4 | Steady labels, with the before/after flicker figure (the strongest demo point) |
| M5 | All of the above at live speed on an M1 |
| Phase 2 | Full write-up and demo video |

Rough size, in sessions (a guess, to be corrected as we go): M1 about 8 to 10, M2 about 6 to 8
(mostly labeling), M3 about 6, M4 about 4, M5 about 3, M6 about 4.

## Phase 1: milestones
| # | Milestone | Main tasks | Done when | Predictions |
|---|---|---|---|---|
| M1 ✅ | **Skeleton** | Data records, clock, `VideoFile` + replay clock, preprocessor, fake detector/tracker, overlay + browser page (`WebView`), event log, `Assistant`, scorer (speed): 10 tasks in DESIGN.md | Any short clip plays end to end under live rules; log + scorer work | P-03 MISSED, P-07 MISSED (drop share; lag rule held); P-05, P-06 HELD |
| M2 ✅ | **Test set** | Collect 12 test videos from download-allowed sources or with creator permission (4 per type, 2 dev + 2 locked; D25); build own labeling tool; label ~20 frames per video (15 random + 5 held) | Answer keys exist for all 12 videos, **before** any real model | none. **Done as:** 9 dev videos (4 tutorial, 3 repair, 2 kit), 153 frames, 538 scored parts; all keys drafted by Claude and checked by Bank (D40); no locked group, no own recordings (D43), so study B is parked |
| M3 ✅ | **Detector** | Own group split (P-02 held, D31); `LabelMapper`; choose and train a detector; score | Scores on ElectroCom61 test and on dev videos, per video type | P-01 domain shift; P-04 leakage inflation. **Done as:** YOLO11n, pretrained via safe conversion (D42), trained on our kinds (D44) with two in-circuit datasets: 90.6% named right on ElectroCom61 test, **8.0% on our videos** (P-01 HELD; P-08 to P-14). P-04 not run (needs a second model) |
| M4 🟨 | **Tracker + smoothing** | `Matcher`, `TagKeeper`, `LabelVoter`; tune on dev videos only | Flicker measured with voter off vs on | **So far:** IouTracker with hold, confirm-before-naming and pieces (D45, D47, D50): new tags on falcon_blink 52.9 → 18.1 per min (P-19 to P-22); grouped display (D46): labels cover 67% less of the picture (P-23 held). Kind voting dropped (K-20). Remaining churn comes from the detector |
| M5 | **Speed** | Per-stage timing; ONNX; smaller input; detector every N frames | < 33 ms per frame, measured | **So far:** M1 GPU (P-16) and INTER_LINEAR resize (P-18): 29.8 ms per frame on AC power (on battery up to 50 ms). Still to test on a 30 fps video |
| M6 | **Values** | Resistor bands / chip markings only when readable | Values scored against `value` / `null` in answer keys | (to write before M6) |

## Phase 2: write-up and demo
- Final run on the **locked** videos (once), scores per type.
- README in Parts, one Part per milestone (Question / Where the idea came from / Files /
  Result / What it answered / What it raised).
- Short demo video of Ada labeling a bench video.

## Targets (placeholders; reset after the first real run)
| Measure | Target |
|---|---|
| Part kind named right | ≥ 90% |
| Flicker on still parts | < 1 change per minute |
| Speed | < 33 ms per frame |
| Invented labels on `other` parts | as close to 0 as possible |

## Next session
1. Plan the labeling of extra training frames: other licensed videos (never the 9 test videos), plus "nothing
   here" negatives (code screens, web pages, hands) for the false alarms found in K-20 and K-21.
2. M5: speed test on a 30 fps video, plugged in.
3. Optional overnight: P-17 (kinds-only run) when the Mac is idle.
4. Consider moving the repo off the iCloud-synced Desktop (iCloud storage is full).
