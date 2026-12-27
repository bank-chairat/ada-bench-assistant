# Ada: a bench assistant that names electronic parts on video

Ada watches a video of an electronics bench. You drag a box around a part and she names it, and she says whether she is sure or guessing. She
also labels parts live on the video and answers typed questions from written notes. Everything runs on a Mac M1 with 8 GB of memory. No cloud AI is used.

**Summary.** On a locked test of 7 public videos (329 parts), Ada names **82.4%** of the parts right when the part is marked with a box. When she says she is
sure, she was right on **506 of 526** parts over both tests (96%). A sure answer takes about 0.07 seconds on the Mac. Finding every part on her own is much harder: live labels name
**29.8%** of the parts on the same test. The gain that mattered most came from swapping the "eyes" of the naming model for DINOv2 and changing nothing else: 72.6% to 84.7% in a side by
side on practice parts.

## Contents
- [How it works](#how-it-works)
- [Results](#results)
- [Scope and limits](#scope-and-limits)
- [How the project was run](#how-the-project-was-run)
- [Part 1: Can a detector label a bench video live?](#part-1-can-a-detector-label-a-bench-video-live)
- [Part 2: Where is the score lost?](#part-2-where-is-the-score-lost)
- [Part 3: Can Ada name a part that someone marks?](#part-3-can-ada-name-a-part-that-someone-marks)
- [Part 4: Do better eyes help?](#part-4-do-better-eyes-help)
- [Part 5: Can the same eyes fix the live labels?](#part-5-can-the-same-eyes-fix-the-live-labels)
- [Part 6: Can a small local model answer questions?](#part-6-can-a-small-local-model-answer-questions)
- [What did not work](#what-did-not-work)
- [Run it](#run-it)
- [Glossary](#glossary)
- [Related work](#related-work)
- [Credits and licenses](#credits-and-licenses)

## How it works

```mermaid
flowchart LR
    V[Bench video or camera] --> D[Our detector<br/>YOLO11s]
    D --> L[Live labels on the video]
    V --> M[You drag a box<br/>around a part]
    M --> E[DINOv2-small looks twice:<br/>near, and with surroundings]
    E --> N[Our small naming model]
    N -->|70% sure or more| S[Name, Ada is sure]
    N -->|less sure| Q[qwen3.5:4b also looks]
    Q --> G[Name, a guess, and a second guess]
```

- **Marking a part.** DINOv2-small, a public vision model from Meta, turns the picture inside the box into numbers. A very small model that we trained on our own labels turns
  those numbers into one of 16 kinds: resistor, capacitor, chip, switch and so on.
- **Sure or guessing.** If our model is less than 70% sure, qwen3.5:4b on the same Mac looks at the part too, and the two opinions are added up.
- **Live labels.** A YOLO11s detector that we trained draws boxes on the video all the time.
- **Questions.** Typed questions are answered from short notes in `catalog/notes`, with the source shown.

## Results

*Table 1. Naming a part that is marked with a box. The boxes are the exact boxes of the answer key.*

| Step | New test, with qwen (329 parts) | Old test, without qwen (667 parts) |
|---|---|---|
| qwen3.5:4b alone, 16 names to choose from (P-67) | 49.8% | not run |
| Small model on our detector's layers (P-68) | 66.9% | 66.7% |
| Upper detector layers trained on cut-out parts (P-71) | 72.6% | 67.8% |
| **DINOv2-small with our small naming model (P-73)** | **82.4%** | **78.3%** |

With qwen, the old test reaches 81.0%, measured with a slightly different and faster question (P-77).

*Table 2. Side by side on 884 practice parts. Same parts, same training, same small model on top. Only the eyes differ. No qwen.*

| Eyes | Named right | Right name in the best two | Right when "sure" |
|---|---|---|---|
| Our two detectors | 72.6% | 82.5% | 93.2% |
| **DINOv2-small** | **84.7%** | **91.3%** | **96.5%** |
| Both, averaged | 83.8% | 91.6% | 97.4% |

*Table 3. Live labels: Ada has to find and name every part by herself.*

| Detector | New test, parts named | Old test, parts named |
|---|---|---|
| Starting point, trained on public photos | 10.9% | 22.2% |
| + 36 labeled lesson photos (P-64) | 23.7% | 34.6% |
| **+ 32 labeled pictures of soldered boards (P-66)** | **29.8%** (72.6% right when shown) | **38.4%** (82.1% right when shown) |

These scores use two detectors and zoomed quarters of each frame. The command under [Run it](#run-it) uses one detector, which is faster and was not scored this way on the tests.

*Table 4. Time to name one marked part on a Mac M1 with 8 GB (P-76).*

| | Usually | Slowest |
|---|---|---|
| Our model, all that is needed when Ada is sure | 0.07 s | 0.09 s |
| qwen, asked only when Ada is guessing | 4.85 s | 6.35 s |

With `--quick-look`, qwen gets the list of names before the picture. That took 2.7 s against 4.1 s in a second run, and named 4 of 329 test parts fewer right (P-77). qwen is loaded when Ada starts, which takes about
20 seconds once.

## Scope and limits
- **The two main scores are for different jobs.** 82.4% is for naming a part that is already marked. 29.8% is for finding and naming every part. They must not be mixed.
- **The tests are small.** The new test has 7 clips and the old one 6. Frames of one clip look alike, so a difference of a few points can be luck.
- **The new test was used several times.** It was scored five times for marked parts, and one choice (how to treat qwen's answers) was made after seeing it. 82.4% may be a little hopeful.
- **The boxes were exact.** An earlier version of the naming model lost 0.5 and 4.3 points when the boxes were drawn sloppily (P-69). This was not repeated for the current one.
- **Weak kinds.** Transistors (2 of 21 on both tests), diodes (1 of 12), and buzzers on the new test (0 of 8).
- **Labels.** The bench pictures and the answer keys were labeled with the help of an AI assistant (Claude) and checked by drawing the boxes on the pictures. No second person checked them.
- **DINOv2's training pictures are not known to us.** It never saw our names or boxes, but we cannot rule out that it saw a picture from a test video.

## How the project was run
- Every experiment has a number (P-01, P-02, ...) and a **prediction and a pass rule written before the run**. Results are marked HELD or MISSED, and misses stay in the record.
- Settings are chosen on practice pictures. The test videos are never used for training.
- Test videos, answer keys and scoring are kept away from the training code.
- The full notebook is [PROGRESS.md](PROGRESS.md), the decisions are in [DESIGN.md](DESIGN.md), and what was learned is in [LEARNING.md](LEARNING.md).

## Part 1: Can a detector label a bench video live?
**Question.** Can a small detector, trained on public photos of parts, label the parts in a real bench video?

**Where the idea came from.** ElectroCom61 is a public set of labeled photos of electronic parts. It looked like enough to start.

**Files.** `ada/detector.py`, `ada/tracker.py`, `ada/zoom.py`, `experiments/part3_detector`

**Result 1: Clean photos did not prepare the detector for real benches.** The models named 92 to 94% of parts on clean photos and 7 to 11% on real video (K-26).

**Result 2: A few well chosen pictures helped more than settings.** 36 lesson photos and then 32 pictures of soldered boards took the new test from 10.9% to 29.8%, together with asking two
models and looking at zoomed quarters of the frame.

**What it answered.** Live labels work on easy scenes. They do not reach a useful level on crowded boards.

**What it raised.** Is Ada failing to see the parts, or failing to name them?

## Part 2: Where is the score lost?
**Question.** Of the parts Ada does not name, how many did she notice at all?

**Where the idea came from.** A night of labeling gave about 6 points. That was too slow.

**Files.** `experiments/p67_name`, `tools/score_name_test.py`

**Result 3: A faint box was already on 56.5% of the parts, but only 29.8% were named.** So part of the gap was naming, not finding.

**What it answered.** Finding and naming are two jobs and can be worked on apart.

**What it raised.** How good can naming get if a person points at the part?

## Part 3: Can Ada name a part that someone marks?
**Question.** If the user draws the box, how often is the name right?

**Where the idea came from.** Part 2. It also fits how a bench assistant is used: you ask about one part.

**Files.** `ada/pointer.py`, `tools/part_namer.py`, `tools/make_name_test.py`

```
python -m tools.score_name_test experiments/p67_name data/bench_v2
```

**Result 4: Two weak opinions made a stronger one.** qwen alone got 49.8%. A very small model on our detector's inner layers got 58.7%. Together they got 66.9% (P-68, HELD).

**Result 5: qwen's mistakes had a pattern.** When unsure it answered "potentiometer", 118 times on a test that has none. Ignoring that one word made it useful.

**What it answered.** Marking a part is a realistic way to use Ada.

**What it raised.** More pictures and a better question both stopped helping (K-55, P-72). What was still holding naming back?

## Part 4: Do better eyes help?
**Question.** What happens if only the eyes change, and everything else stays the same?

**Where the idea came from.** Three fixes in a row had given little, and none of them had touched the inner layers of our detector, which had learned from few pictures.

**Files.** `ada/dino.py`, `tools/make_namer.py`, `experiments/p71_namer/side.py`

**Result 6: DINOv2-small won clearly.** 84.7% against 72.6% on practice, 82.4% against 72.6% on the new test, 78.3% against 67.8% on the old test (P-73, HELD). Switches went from 5 to 34 of 38.
Boards and breadboards got somewhat worse.

**Result 7: "Sure" can be trusted.** At 70% or more, our model was right on 506 of 526 test parts. That is about half of all parts, and those need no second look.

**What it answered.** The eyes were the limit, not the number of our own pictures.

**What it raised.** Can the same eyes help Ada find parts by herself?

## Part 5: Can the same eyes fix the live labels?
**Question.** Can DINOv2 name the faint boxes, or find the parts the detector misses?

**Files.** `experiments/p71_namer/judge.py`, `experiments/p71_namer/finder.py`

**Result 8: Naming the faint boxes was not enough.** 35.9% on the new test and 38.7% on the old one, with more invented boxes (P-74, MISSED).

**Result 9: A finder on DINOv2 added parts, but fewer than hoped.** With it, 77.0% of practice parts had a box, against 67.8% for the detector alone. The rule was 80% (P-75, MISSED).

**What it answered.** Live labels are held back by finding small parts.

**What it raised.** Finding probably needs many more labeled bench pictures than our 279.

## Part 6: Can a small local model answer questions?
**Question.** Can qwen3.5:4b answer part questions from short notes without making things up?

**Files.** `ada/rag_writer.py`, `ada/knowledge_base.py`, `catalog/notes`, `catalog/rag_questions_*.json`

**Result 10: Mostly yes.** 23 of 24 right on questions it had not seen before, and 12 of 12 on a second new set. In a check on older questions, 42 of 43 were right.
The one wrong answer in the first set gave a transistor's pin order, which the notes do not cover, where it should have said it was not sure.

**What it answered.** Short notes and a rule to say "I'm not sure" go a long way with a small model.

## What did not work

*Table 5. Misses that changed the plan.*

| Tried | What happened |
|---|---|
| Training on zoomed crops (P-58) | Did not pass on practice pictures |
| 2952 older photos of loose parts for naming (P-71) | Rare kinds did not improve on boards |
| Breadboard photos after fixing their labels (K-55) | Naming went from 74.7 to 73.8% on practice |
| A short list for qwen (P-72) | Better on practice, worse on the new test (70.8 against 72.6%) |
| DINOv2 for live labels (P-74, P-75) | Both missed their rules |
| Smaller pictures or fewer names for qwen (P-77) | 3.5 to 4.5 points worse on practice |

One finding is worth a check in any project: in the AI Breadboard photo set, 178 of 266 pictures had labels turned against the picture, almost all by 90 degrees (K-54). Drawing the boxes on the pictures showed it at once.

## Run it
You need Python, [Ollama](https://ollama.com) with `qwen3.5:4b`, and the trained weights. **The weights are not in this repository**, and neither are the test videos.

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover
```

The page without weights, with a stand-in detector:

```
python -m ada.run --videos data/videos
```

With weights in `runs/`:

```
python -m ada.run --videos data/videos --weights runs/p66/p66_640_state.pt --evidence --point runs/p73/point.pt
```

Open http://127.0.0.1:8765, pick a video, and drag a box around a part. Add `--rag` to ask typed questions; it also needs the `nomic-embed-text` model in Ollama.

To measure the speed on your own computer:

```
python -m tools.time_point runs/p73/point.pt data/videos
```

## Glossary
### Detector
A model that draws boxes around things in a picture and names them.
### Named right
The share of all parts in the answer key that got a correct box and the correct name.
### Right when shown
Of the boxes Ada shows, the share that is correct.
### Practice parts
Labeled parts used to choose settings. They are split into five groups: train on four, check on the fifth, and rotate.
### Foundation model
A model trained once on a very large number of pictures, which others build on. DINOv2 is one.
### Sure
Our naming model gives its best name at least 70%.

## Related work
Oquab and others (2023), "DINOv2: Learning Robust Visual Features without Supervision" ([arXiv 2304.07193](https://arxiv.org/abs/2304.07193)). Shows that a model trained on many pictures
without labels gives features that work for many tasks without more training. Ada uses the small version, unchanged, as her eyes.

Akyon and others (2022), "Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection" ([arXiv 2202.06934](https://arxiv.org/abs/2202.06934)). Shows that looking at slices of a picture finds more
small objects. Ada's zoomed quarters follow this idea.

## Credits and licenses
- **This repository:** AGPL-3.0, see [LICENSE](LICENSE). Ultralytics YOLO is AGPL-3.0, and that license asks projects that use it to do the same.
- **Vision model:** DINOv2-small by Meta, Apache 2.0. Its numbers run in our own code (`ada/dino.py`).
- **Detector:** Ultralytics YOLO11s, AGPL-3.0.
- **Part photos:** ElectroCom61, AI Breadboard, Resistor Detection, and openly licensed pictures from Wikimedia Commons and archive.org.
- **Test videos and lesson pictures:** creators and licenses are listed in the `sources.csv` files under `experiments/`. The videos and frames are not in this repository.
