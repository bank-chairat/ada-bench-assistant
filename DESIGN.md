# Ada: design

A workbench assistant for electronics: video of a bench plays, Ada labels parts live on
screen, and (later) answers typed questions about them from real datasheets, with sources.
Named after Ada Lovelace. Repo: `ada-bench-assistant`.

This file is the **current** design: what Ada is, how she is built, and why.
The history of how we got here (checks, findings, predictions) is in [PROGRESS.md](PROGRESS.md).
When a decision changes, update it here and log the change in PROGRESS.md.

Last updated: 2026-11-23

## Contents
- [Goal](#goal)
- [Scope now / later](#scope-now--later)
- [Design rules](#design-rules)
- [Decisions](#decisions)
- [Data flow](#data-flow)
- [Classes](#classes)
- [Testing and scoring](#testing-and-scoring)
- [Data](#data)
- [Milestones](#milestones)
- [Open questions](#open-questions)
- [To verify](#to-verify)

## Goal
**Demo for applications (A).** Anything that also helps a later study (B: Ada vs general AI)
is marked **[B]**. Daily-tool use (C) is out of scope for now.

Definition of done (v1):
> On the locked YouTube videos, played under live rules, Ada labels the parts in her catalog
> with steady tags, and the README reports measured scores (found / named right / missed /
> invented, flicker, ms per frame).

Study question, written in advance **[B]**:
> On the same frames, how do Ada and a general AI model compare on part ID and made-up labels?

## Scope now / later
| Now | Later |
|---|---|
| Vision: detect, track, label on screen | Question answering (design parked: D13 to D14) |
| YouTube videos played as if live | Live camera, own recordings |
| Typed input only | Voice ("Hey Ada"), speech output |
| Boxes | Segmentation for pins, highlighting, guidance, mistake warnings |

## Design rules
1. **Small parts.** One job per class. Every part has a `Fake` version with simple known output,
   so each part can be tested alone and real parts are swapped in one at a time.
2. **Log everything.** Ada writes a JSON Lines log (one record per line). A separate `Scorer`
   reads the log plus the answer keys. Ada's code never opens the answer keys.
3. **Live camera is the general case.** Ada only ever asks a source for "the newest frame and
   its time". A YouTube file is a stand-in that imitates a camera.
4. **Only past and present.** Nothing in Ada may use a future frame (no look-ahead smoothing).
5. **Honest output.** When Ada is unsure she says so ("unknown part", kind only, "I'm not sure").

## Decisions
Each decision: what we chose → why. Full history in PROGRESS.md.

| ID | Decision | Why |
|---|---|---|
| D1 | Goal is the demo (A); note anything useful for the study (B). | A gives a finished result for applications; B can be added later if test rules are kept from day one. |
| D2 | Parts live in a **catalog file** that grows. Two levels: **label only** (training pictures + test frames) and **full** (+ datasheet). | "Any part" can't be collected; a fixed list is too limiting. A catalog grows with data. Datasheets are only needed for questions. |
| D3 | *Later:* `DatasheetFinder` searches outside sources; downloads untrusted; found sheets checked against the label; answers marked "unverified". | Lets the catalog reach "full" faster without risking wrong datasheets. |
| D4 | Labels always give the **kind** ("resistor", "chip"). Value or part number only when confident **and** steady for ~1 s. | Small markings are often unreadable on video, even for a person; guessing would be making things up. |
| D5 | **Two loops** at the same time: fast loop every frame (<33 ms), slow loop only on a question (~1 to 3 s). | A 2 s answer can't fit in a 33 ms frame; one loop would freeze the video. |
| D6 | Each part gets a tag that stays with it. Basic scene memory (tag, kind, when seen) comes with the first Q&A. Answers use the screen + memory **up to the moment asked**. | Questions are about parts by name, often after they left the frame ("the chip just shown"). |
| D7 | *(Replaced by D12.)* Pause = camera held; "this" = part nearest the center. | none |
| D8 | Tag style: reference designator + kind, e.g. `U1 · chip`, `R2 · resistor`. Letters follow IEEE 315 / ASME Y14.44. | The engineering convention for schematics and boards; still readable by non-engineers. |
| D9 | Small parts with fakes (design rule 1). | Easy to test, easy to find what broke. |
| D10 | JSON Lines log + separate Scorer (design rule 2). | Per-stage timing shows what is slow; the question → resolve → retrieve → answer trail shows what is wrong. **[B]** gives an error breakdown by stage. |
| D11 | Live camera is the general case. `VideoFile` imitates it with an internal replay clock (real-time pacing, frame dropping, no look-ahead) and marks edited segments. `LiveCamera` can record sessions for later replay tests. | YouTube is only a stand-in; nothing else in Ada should know which source it has. |
| D12 | Each frame carries **steadiness** (picture change) and **quality** (blur) scores. Paused video = perfect steadiness + `frozen` flag, so the D4 1-second check isn't fooled. Low-quality frames don't change labels. "This" = part nearest the center; Ada asks back if unclear. | Unifies "held camera" and "paused video"; shake and blur shouldn't cause flicker. |
| D13 | *(Parked.)* Answers: local language model with guard rails: sees only retrieved passages; a Python `Calculator` does arithmetic; an `AnswerChecker` checks every number and source, else "I'm not sure". Template writer kept as Fake and study baseline. | Keeps "zero made-up answers" without giving up flexible wording. **[B]** gives three systems to compare. |
| D14 | *(Parked.)* Mac has ~8 GB (to confirm) → small local models (~1 to 4B parameters, 4-bit). If none meets targets, demo uses templates and the result is reported. | Memory is shared with video and the detector. |
| D15 | Seeing score per labeled frame: **found** (IoU ≥ 0.5), **named right**, **missed**, **invented**. IoU logged for every match. Flicker = label changes per minute on a still part. Speed = ms per frame + dropped frames. | Standard-style matching; logging IoU lets us change the cut-off later without relabeling. |
| D16 | Test frames per video: 15 random (script, skipping edited segments) + 5 hand-picked "held/zoomed" moments, scored separately. Own small labeling tool reusing `Overlay` + `PartCatalog`. `value` filled = readable on screen; `null` = not readable; known-but-not-visible → `note`. | Random frames avoid picking easy shots; held moments match real use. Own tool respects the no-third-party-code rule. |
| D17 | Datasets: check license and ~10 sample images by hand; zip export only (no vendor SDK); `LabelMapper` maps each dataset's class names to catalog kinds. | Uploaders choose licenses; class names are messy across datasets. |
| D18 | First training set: **ElectroCom61**. Keep license + cite the paper. Score on its own test split **and** on our YouTube frames. | Best candidate found; the two scores show the domain-shift gap (P-01). |
| D19 | Train on all 61 ElectroCom61 classes; `LabelMapper` shows kind + tag. Check its split for group leakage (P-02) before trusting its test score. | Keeps all detail; score at class level and kind level. |
| D20 | Tracker = three classes: `Matcher` (same part as before?), `TagKeeper` (tags; keep ~1 s through brief hiding), `LabelVoter` (most common label over ~15 past frames). Settings tuned on dev videos only. | Each fixes one kind of instability, so a failure points to one class; voter off vs on gives the flicker result. |
| D22 | Test videos are general purpose: (a) Arduino/breadboard tutorials, (b) unboxing/kit reviews, (c) repair/soldering. Each video tagged by type; scores reported per type. Parts not in the catalog are labeled `other`; Ada giving an `other` part a kind = invented. | One blended score would hide where Ada is weak; `other` parts test the honest "can't tell" behaviour. **[B]** general AI likely names everything. |
| D23 | Target 12 test videos: 4 per type (2 dev + 2 locked), different creators across dev/locked. Assumed available (K-08 not run); if a type has fewer than 4, use what exists and report the shortfall. | 240 labeled frames is a manageable answer key. |
| D24 | Display from M1 = local browser page, served on 127.0.0.1 only. `WebView` (own thread, aiohttp) serves the page and one WebSocket: Python → page JPEG frames + JSON (scene log, status); page → Python play/pause, mode, later questions. Sends only the newest frame (skips, never queues). JPEG encoding timed as its own stage. Fake `WebView` saves frames to disk. | Matches the final app from the start; one two-way connection is reused when chat is unparked; skipping keeps the page live. |
| D25 | Test videos only from sources that allow downloads (Wikimedia Commons, Internet Archive, download-enabled Vimeo, creators' own links) or with the creator's written permission. No downloading or screen-capturing YouTube. YouTube is used only to find creators. CC-licensed files may appear in the demo, with credit. YouTube-sourced frames are never used for training. | YouTube's Terms (Permissions and Restrictions) forbid downloading/reproducing except as authorized, and automated access. Downloaded files also give repeatable tests without player clutter. |
| D26 | Repo layout: root has README, PROGRESS, DESIGN, PLAN, LEARNING, requirements.txt, .gitignore. `ada/` = the app (one file per class; `ada/web/` = page). `tests/` = one test file per class. `tools/` = scorer and labeling tool (outside Ada). `experiments/` = one folder per check or prediction. `catalog/` = parts catalog + LabelMapper file. `data/` not in git: datasets, videos, answer keys, logs, weights. Repo lives at `~/ada` (moved 2026-12-18 from the iCloud-synced Desktop, whose full iCloud storage broke Preview and copies; GitHub remote bank-chairat/ada-bench-assistant; `data/` and `runs/` local only, links inside `data/` re-pointed to `~/ada`). | Ada is an app, not only experiments. Keeping `tools/` apart from `ada/` makes "Ada never opens the answer keys" visible in the folders. Answer keys stay private until the final locked run. |
| D27 | Detector: **Ultralytics YOLO**, smallest size first (nano), latest version at M3. Ada's repo is released under **AGPL-3.0** to comply. Weights only from Ultralytics' official release; check at M3 how its loader handles pickles (K-xx) before loading. The `Detector` interface keeps the model swappable (e.g. RF-DETR Nano/Small, Apache 2.0) if the license or results ever need it. | The most common real-time detector (largest docs, tutorials and examples; widely recognized on a resume), like React for web. Its free license is AGPL-3.0, which requires publishing the whole project's source and trained weights; Ada is a public portfolio project, so that is acceptable. |
| D28 | Training: on the M1 first; free Google Colab if training is too slow (ElectroCom61 license allows uploading). Same split and same scoring either way. | Mac keeps everything local; Colab is the fallback for speed. |
| D29 | README written as a skeleton now: 8 Parts in build order (skeleton, test set, leakage, detector, steady labels, speed, values, final locked run), each with planned tables and figures; one `summarize.py` per Part rebuilds them from saved results. | Each milestone knows in advance which table or figure it must produce, so the write-up fills itself in as the work is done. |
| D30 | No deadline. Work in session-sized tasks (1 to 2 hours), keep a pick-up card at the top of PROGRESS.md, and aim for showable checkpoints (after M1, M3, M4, M5). | Bank works when he feels like it; the project must be easy to resume and worth showing wherever it stops. |
| D31 | Our own **group split** of ElectroCom61. Groups = chains of twins (same part types, background, phone, ≤ 60 s apart); whole groups go to train, valid or test (about 70/20/10). Images we can't place (no timestamp, ambiguous, or no CSV row) go to **train only**, never test. Official split kept only to measure inflation (P-04). | P-02 held: 42% of the official test images have a near-duplicate in train. Unplaceable images can't be checked, so they must not reach the test set. |
| D32 | Frame picking per test video (updates D16): **15 random frames inside the bench stretch** (the part of the video where the bench is on screen, marked by Bank), **5 hand-picked** held/zoomed moments, and **3 random frames outside the stretch** where the correct answer is "no parts". Random frames are at least 2 s apart, skip marked edits (title cards etc.), and come from a recorded random seed. | Many videos are mostly people; random frames over the whole video would waste labeling. Marking where the bench is doesn't depend on how hard frames are, so the choice stays fair. Outside frames test whether Ada invents parts on empty scenes. |
| D33 | Labeling rules: label electronic components only (boards, modules, chips, LEDs, buttons, resistors, capacitors, sensors, motors). Don't label wires, cables, paper or laptops (tools: see D38). Label what you see, not what the description says. If unsure what a part is, skip it. Every frame is labeled by what is visible, whatever its pick type. Added 2026-11-25: one tight box per part, never one box around a group; parts in a row too small to separate → skip; partly hidden parts you can still identify → box the visible part; button caps → `switch`. | In `mit_sp3` the description says "LEDs" but the round colored caps look like push buttons; wires are everywhere and not in the training classes; a missing label costs less than a wrong one. |
| D34 | **`ignore` boxes** in answer keys: draw one around an area with parts you can't separate or identify (a blurry row, a tangle under a hand). The scorer will leave Ada's boxes inside it out of the score (neither invented nor missed). **Self-check:** after labeling a video, relabel 3 of its frames later without looking at the first labels and compare, to estimate how often the answer key itself misses parts. | A person labeling busy frames will miss some parts; without this, Ada would be marked "invented" for finding them. Detection benchmarks commonly mark such regions as difficult or crowd (from memory, to cite before the write-up). The self-check turns "I might miss many" into a measured number for the write-up. |
| D35 | Claude may **draft** labels when Bank asks, but only as drafts: they go into the answer key marked `draft` / `label_source: claude_draft`, count as labeled only after Bank checks each frame and presses Confirm (or edits it), and become `claude_draft_checked_by_bank`. Videos with drafted labels are **excluded from the Ada vs general AI comparison (study B)**, and the write-up says how each key was made. Added 2026-11-25: drafts are allowed for **dev** videos only; **locked** videos are labeled by Bank alone, with no drafts. | Bank asked for help with `mit_sp3`. Drafts save time, but a general AI writing the key would bias study B, and drafts can anchor the checker, so the source of every frame stays on record. |
| D37 | No emailing creators for permission. Test videos come only from sources whose license and download are already offered (D25), or from Bank's own recordings later. | Bank's choice (2026-12-11). Narrows D25: "creator's written permission" is no longer a route. |
| D38 | **Tools are labeled too** (updates D33): multimeter, soldering iron, screwdriver, tweezers, pliers/cutters, test probe, as kinds starting with `tool:`. The scorer reports tools **separately** from components, and only on videos labeled after 2026-12-11 (the MIT keys did not label tools). Ada has no tool training data yet (ElectroCom61 has none), so tool scores start at zero until a tool dataset is found; tools join the catalog as label-only parts when it is. Laptops, paper and wires are still not labeled. | Bank: tools matter on a real bench (later guidance like "use the multimeter"). Keeping them separate stops them from dragging down the component scores while Ada can't detect them yet. |
| D39 | **Repair videos: products and unlisted tools** (adds to D33/D38). Label visible parts that match our kinds (loose capacitors, resistors, chips on an opened board, LEDs only if big enough to box one by one). Draw `ignore` boxes around whole products (bulbs, lamp housings, driver boxes) and LED strips. Tools in our list get their `tool:` kind; tools not in the list (clamp meter, plug-in power meter) get `ignore` boxes, not new kinds. Magnifiers are not labeled (like laptops and paper). Hand-drawn circuit diagrams get no boxes: a box from Ada there counts as invented. | Big Clive repair videos (2026-12-11) show mostly finished products, not loose parts. Calling "LED" on a bulb is neither clearly right nor wrong, so it should not count either way. Adding a kind for every new tool would keep changing the catalog. Drawn diagrams are a useful false-alarm test. Bank agreed 2026-12-11. |
| D40 | **Claude drafts all answer keys from now on** (updates D35). Bank checks each frame for box positions and anything he recognises, then confirms. Every key stays marked `claude_draft_checked_by_bank`. All current videos are dev; the locked group is empty. | Bank's choice (2026-12-11): labeling by hand is slow and he cannot always tell kinds apart. Cost: the test set measures agreement with Claude's labels, not independent truth, and study B (Ada vs a general AI) has no fair keys. Study B is parked until someone other than an AI labels a set (Bank later, after L-32, or another person). |
| D41 | **YOLO trained from scratch** (no pretrained weights), M3 task 3. Ultralytics' official pretrained weights are `.pt` pickles (checked on their Hugging Face page, 2026-12-11); code-free copies exist only from other uploaders. | Keeps D21 as written. If from-scratch scores clearly too low on our videos, that measured result is the reason to revisit, not a guess. |
| D42 | **Pretrained YOLO weights allowed through a safe conversion** (updates D21 and D41). The official `yolo11n.pt` (Ultralytics GitHub release) goes in `~/Downloads/untrusted/weights/`. `tools/safe_weights.py` lists its pickle imports by reading the file as data and refuses anything outside an allowlist (torch and Ultralytics building blocks only), loads it with `weights_only=True`, and saves only the numbers as our own file `runs/pretrained/yolo11n_state.pt`. Training builds the model from the .yaml and copies those numbers in. The file's SHA-256 is recorded. | P-01 measured 2% named right on bench video from scratch (D41's revisit condition). Bank chose this option (2026-12-11). The check was run in a separate workspace first: 29 imports, all allowed; 493 of 499 tensors transfer. |
| D43 | **No own recordings for now** (option C ruled out by Bank, 2026-12-12). Training data must come from public datasets with a clear license, or from labeled frames of licensed videos that are not in the test set. | Bank's constraint, and the project's framing from here on: **Ada works with limited, imperfect public data** (as most real projects do). Consequences: study B stays parked (no non-AI keys); bench-like data is limited to what others published; findings about getting the most out of limited data are worth noting for B. |
| D44 | **Train on our kinds, not on ElectroCom61's 61 classes.** 17 classes: our 15 component kinds, `other`, and `hidden` (pin headers, IC sockets, heat sinks, fuse holders: learned, never shown or scored). Each source maps to these (`catalog/electrocom61_to_kind.json`, `catalog/source_to_kind.json`); wires and resistor legs are dropped. Extra sources go to train only; ElectroCom61's group-split valid and test keep their roles. | Datasets name things differently ("capacitor" in AI Breadboard could be any of six ElectroCom61 classes). Training on what we score also stops look-alike mix-ups within a kind (MOSFET vs BJT) from costing anything. Fine names stay in the original labels if ever needed. Agreed 2026-12-12. |
| D45 | **Tracking rules (M4).** A new detection continues an existing part if it has the same kind and overlaps the part's last box (IoU ≥ 0.3, best overlaps first, one to one). A part missed by the detector keeps its tag for 1 s (held: drawn at its last place, dimmed), then is dropped. A new part gets the next free number for its letter (R1, R2...); numbers are never reused within a video. | So one tag means one physical part for as long as it is on screen. Agreed 2026-12-13. IoU 0.3 (looser than scoring's 0.5) because parts move a little between frames. |
| D46 | **Display on a crowded board (resolves D36).** Every box is drawn. Tags are grouped by kind when several of the same kind are close together ("LED ×10"); the part nearest the centre of the picture gets its own full tag. The side panel always lists every part. | Ten tags on ten LEDs cover the board. Agreed 2026-12-13. Built 2026-12-14: same-kind parts are "close" when their centres are within 1.5x the larger box side; group tag "R x3"; other single parts show just their tag ("R2"); boards/breadboards are the focus only when nothing smaller is shown. `ada.run --overlay full` keeps the old overlay. |
| D47 | **Confirm before naming, merge nested boxes** (adds to D45). A new part is a candidate until seen in 3 frames within 1 s; only then does it get a tag and appear. Before matching, of two same-kind boxes where the smaller lies 70%+ inside the larger, only the larger is kept. | P-19 run: 208 tags for a video with one breadboard and one Arduino; 118 tags lived only about the 1 s hold (one-off flashes); breadboard 78 and board/module 62 tags. Bank agreed to try (2026-12-13). Cost: a real part appears about 3 frames later. |
| D49 | **Ada shows parts at confidence ≥ 0.4** (the scorer stays at 0.25 so all scores remain comparable). | P-21: on our videos 0.4 keeps named right at 7.8% (0.25: 8.0%) and removes 28% of false boxes; higher costs real parts. Bank agreed (2026-12-13). |
| D50 | **Pieces belong to their part** (adds to D47). A leftover same-kind box that nests 70%+ (either way) with a part just missed continues that part. A leftover box lying 70%+ inside a shown part of the same object (same kind, or board/module and breadboard) is a piece of it and is dropped. | K-20: the Arduino and breadboard are detected in changing pieces, partly called the other big kind; a second, larger box round a resistor got a new tag. Replaces the planned kind-voting D48, which the pictures did not support. Bank agreed (2026-12-13). |
| D51 | **Extra training data (option A): no "no derivatives" (ND) footage in training.** Bench frames from licensed videos outside the test set (first: The Ben Heck Show 55, CC BY-NC-SA 3.0; DIY Tryin 18 was planned but archive.org answers 401 Authorization Required for its video, i.e. access is restricted, so we skip it rather than work around it), drafted by Claude, spot-checked by Bank. "Nothing here" pictures: screens generated by `tools/make_screens.py` (code, web pages, datasheets; empty labels). `tools/sample_frames.py` refuses test-set videos. Each addition is trained and scored as its own step. | K-20, K-21: false alarms on hands and screens; P-13: in-circuit data helped. Whether training on ND footage is allowed is a legal question we cannot settle, so we stay on the safe side. NC-SA: if trained weights are ever shared, keep them non-commercial and under the same licence. Labels by Claude (2026-12-14). |
| D52 | **Detect only inside black bars** (`ada/bars.py`, on by default in Ada and via `--crop-bars` in the scorer). Keep the "nothing here" screens in training (kinds_screens is the current model). | P-25: invented breadboards 42 → 12, falcon_pushbutton 2.17 → 0.56 per frame, nothing else changed. P-24: invented resistors 44 → 1. |
| D53 | **kinds_bench is the current model** (kinds_screens data + 27 Ben Heck 55 frames, 5x). Tiles not adopted. | P-26 HELD: invented boards 45 → 26, named right 7.1%, invented 0.39 per frame. P-27: tiles +0.7 points for twice the false boxes and 10x the detector calls. |
| D54 | **Train on a cloud GPU (Kaggle), not the Mac; pilots before full runs.** Upload only training sets and our code (`tools/pack_for_cloud.py`); test videos, answer keys and scoring stay on the Mac. 25-epoch pilots, checkpoints every 5 epochs scored on video (`tools/score_checkpoints.py`); a full run only if its pilot beats the baseline pilot. `--patience 20`, `--resume` for cut-off sessions. | Three Mac nights gave small gains (P-24, P-26); kinds_screens peaked at epoch 44 of 144. Kaggle: about 30 GPU hours a week, 12-hour sessions. Bank, 2026-12-16. |
| D55 | **Option B: more public bench pictures from many authors** (Wikimedia Commons, free licenses only, license and author kept per file). Split by author into train and a locked test set; labels drafted by our model and redrawn by Claude, spot-checked by Bank. | P-32/K-26: every model 7 to 11%, noise ±3 points; the limit is in-domain data. Bank chose B over own recordings (2026-12-16). |
| D57 | **Ada's target scene is bench work, and the test should match it.** A new primary test will be built from CC-licensed videos of people working at a bench (breadboard or kit on a table, hands building or pointing, camera at working distance), by creators not used in training or in the current test, picked by that written rule before any scoring. Until it exists, an interim view scores only the current test's key frames that contain a breadboard (`score_detections.py --bench-frames`). The current 9-video test stays as it is and is still reported as "general maker video". Own recordings stay out (D43). | Bank, 2026-12-18, after looking at the test frames: many show product teardowns, classroom crowds, a browser page or motion smear, which is not what a bench assistant sees. Rule and subset written before any bench score was seen. |
| D58 | **Question answering unparked (updates D13, D14).** Typed chat in the page (`ask` over the D24 WebSocket). Slow loop in its own thread (`QuestionLoop`, D5) with `SceneMemory` (D6) frozen at the moment asked, `PartResolver` (tag, then "this" = small part nearest the centre (D12), then kind word) and, step 1, a rule `AnswerWriter` that only reports what the detector found and says so ("I can see", never "there is"; a missing kind is "may be there"). Every question logs question, resolve and answer (D10). Step 2 is RAG for part questions: notes and datasheets split into chunks, a small local embedding model, top 3 passages shown and logged, a small local language model via Ollama answering only from them with sources, and D13's checker. Mac confirmed: M1, 8 GB (D14), so about 3B parameters, 4-bit. Ollama's weights are others' weights in GGUF (no code, unlike `.pt` pickles); allowing them needs Bank's yes, as D56 did for YOLOE. | Bank wants to talk to Ada and to learn RAG (2026-12-19). The detector misses many small parts, so rule answers must be honest about it; holding a part close plays to the detector's strength (large parts about 58% named right). A vision model that looks at the frame (a cloud model's API) is the only fix for missed parts; kept as a later option because it costs money and sends frames off the Mac. |
| D59 | **Local language and vision models via Ollama allowed (updates D21, D56, D58).** Bank's yes, 2026-12-19: Ollama (official app) with Qwen 3.5 4B (main: RAG answers and, later, looking at a paused frame), Qwen 3.5 2B (fallback if Ada stutters next to the detector) and nomic-embed-text (embeddings for retrieval). GGUF files from Ollama's official library only, which carry no code (unlike `.pt` pickles). Thinking mode off for speed. Answers must come from retrieved passages, never from the model's memory. | Researched 2026-12-19: newest models that fit 8 GB next to macOS and the detector. Qwen 3.5 4B is about 3 GB at 4-bit, natively multimodal (images and video), Apache 2.0. Gemma 4 E4B is a 6.6 to 9.5 GB download, Qwen 4 open weights start at 35B, Bonsai 27B exists only as an unofficial 4.4 GB upload. Small models hallucinate facts often (about 80% on one test), which is why answers go through RAG. |
| D60 | **Live camera, nothing saved** (adds to D11, keeps D43). `LiveCamera` reads a webcam or an iPhone (Continuity Camera) with `ada.run --camera N`; a thread keeps only the newest picture, pause freezes it, Play again starts the clock over. Frames stay in memory and go only to the page and the local models; nothing is written to disk, so D43 (no own recordings for data) still holds. Live runs are not scored: there is no answer key for them, so the bench test stays the measure of the detector. | Bank, 2026-12-20: "we didn't add a function where we actually hold the camera on the actual bench". Ada was built for this (D11); using it is not recording it. |
| D61 | **The page picks the source** (adds to D11 and D60). A source menu lists the cameras the browser sees and the test videos in Ada's video folders. A page camera's pictures go to Ada over the page connection and stay in memory (D43 and D60 still hold). Ada opens only listed videos. | Bank, 2026-12-20: choose test videos, the laptop camera or the iPhone in the interface. OpenCV from Terminal cannot see Continuity Camera; Chrome can. |
| D62 | **One outside vision model allowed: DINOv2-small (updates D21).** Bank's yes, 2026-12-26. Meta's official file on Hugging Face (Apache 2.0), safetensors only, checked against the SHA-256 on its page by `tools/get_dino.py`. Its numbers run in our own code (`ada/dino.py`), checked to give the same output as the official code. | Our detector's inner layers learned from too few pictures (K-55, P-72). Stays only if it wins the side by side (P-73). |
| D63 | **LICENSE file added: AGPL-3.0** (carries out D27). | The repository had no license file, though D27 chose AGPL-3.0 because of Ultralytics YOLO. |
| D56 | **YOLOE (open-vocabulary YOLO) allowed** (updates D21, D42). Official `yoloe-26s-seg.pt` from Ultralytics' GitHub release goes in `~/Downloads/untrusted/weights/` and is converted like D42 (`tools/safe_weights.py`, allowlist plus `ultralytics.nn.tasks.YOLOESegModel`). For text prompts, Ultralytics' own CLIP package (from Ultralytics' GitHub) and its text encoder (`mobileclip2_b.ts`, about 254 MB, stored in `~/Downloads/untrusted/weights`) may be installed once. | Every closed-set model sits at 7 to 11% on our videos (P-32, P-33); a model pretrained on far broader image and text data might transfer better. Checked in a separate workspace (2026-12-18): file SHA-256 48f24206...0654, 34 pickle imports, only YOLOESegModel outside the D42 allowlist. Bank agreed 2026-12-18. |
| D21 | Outside code: **allowed** = well-known open-source packages from official sources (pip / Homebrew), pinned in `requirements.txt` (e.g. PyTorch, OpenCV, NumPy). **Not allowed** = code inside downloads (zips, repos, notebooks), unneeded vendor SDKs, others' pickles. Weights we didn't train: code-free formats only (e.g. safetensors). | Training and video need standard libraries; the real risk is unknown code and pickles. `requirements.txt` shows exactly what outside code runs. |

## Data flow

```mermaid
flowchart TD
    subgraph FAST["Fast loop: every frame, under 33 ms"]
        A[VideoSource<br/>file or camera] --> B[Preprocessor<br/>resize, steadiness, quality]
        B --> C[Detector<br/>find parts]
        C --> D[Tracker<br/>match, tags, smooth]
        D --> E[Overlay<br/>boxes and tags on screen]
    end
    D --> F[SceneState<br/>latest scene, locked]
    F --> G[SceneMemory<br/>tags, when seen]
    subgraph SLOW["Slow loop: only on a question, 1 to 3 s (parked)"]
        H[QuestionInput<br/>typed or scripted] --> I[PartResolver<br/>which part?]
        I --> J[KnowledgeBase<br/>datasheet passages]
        J --> K[AnswerWriter<br/>+ Calculator, AnswerChecker]
        K --> L[AnswerOutput<br/>chat]
    end
    F --> I
    G --> I
```

The same flow as a table, in case the diagram doesn't render:

**Fast loop** (every frame, under 33 ms)

| Step | Class | Gets | Gives |
|---|---|---|---|
| 1 | `VideoSource` | none | newest `Frame` (file or camera) |
| 2 | `Preprocessor` | `Frame` | `Frame` resized, with steadiness and quality scores |
| 3 | `Detector` | `Frame` | `Detection`s (boxes + class) |
| 4 | `Tracker` | `Detection`s | `Track`s with steady tags (U1, R2, ...) |
| 5a | `Overlay` | `Frame` + `Track`s | picture on screen |
| 5b | `SceneState` | `Track`s | latest scene, locked so the slow loop can copy it |
| 6 | `SceneMemory` | scenes over time | which tags were seen, and when |

**Slow loop** (only on a question, 1 to 3 s; parked for now)

| Step | Class | Gets | Gives |
|---|---|---|---|
| 1 | `QuestionInput` | typed or scripted text | `Question` |
| 2 | `PartResolver` | `Question` + snapshot + memory up to the moment asked | which tag the question is about |
| 3 | `KnowledgeBase` | tag + question | datasheet passages with page numbers |
| 4 | `AnswerWriter` (+ `Calculator`, `AnswerChecker`) | passages | `Answer` or "I'm not sure" |
| 5 | `AnswerOutput` | `Answer` | text in the chat panel |

Every class writes to `EventLog` (JSON Lines). `Scorer`, outside Ada, reads the log plus the answer keys.

## Classes
**Data records** (no logic): `Frame` (time, image, steadiness, quality, frozen, edited),
`Detection` (class, kind, box, confidence), `Track` (tag, kind, box, confidence, value,
first/last seen), `Scene` (time + tracks), `Question`, `Answer`.

| Class | One job | Fake version |
|---|---|---|
| `Clock` → Real, Fake | What time it is | Stepped by hand |
| `VideoSource` → `VideoFile`, `LiveCamera` | Newest frame + time | List of made-up frames |
| `Preprocessor` | Resize; steadiness and quality scores | Pass-through |
| `Detector` | Find parts in a frame | Always "a resistor here" |
| `LabelMapper` | Dataset class → kind + tag letter | Identity map |
| `Matcher` | Pair new boxes with existing tracks (IoU) | Pair by order |
| `TagKeeper` | New tags; keep a tag ~1 s through brief hiding | Never expires |
| `LabelVoter` | Shown kind = most common over last ~15 frames | Latest kind |
| `SceneState` | Latest scene; lock + snapshot | (used as is) |
| `SceneMemory` | Tags over time | Preloaded history |
| `Overlay` | Draw boxes and tags | Save image instead of showing |
| `PartCatalog` | Read the parts file; label-only / full | 3-part list |
| `EventLog` | Write JSON Lines | Keep events in a list |
| `Assistant` | Own the parts; run the loops | none |
| *Parked:* `QuestionInput`, `PartResolver`, `KnowledgeBase`, `AnswerWriter`, `Calculator`, `AnswerChecker`, `AnswerOutput` | See D6, D13 | none |
| *Outside Ada:* `Scorer`, labeling tool | Grade logs; make answer keys | none |

## Testing and scoring
- **Live rules for scored runs:** real-time pacing, newest frame only, dropped frames counted,
  no look-ahead, one pass, no pause. Pausing is allowed in manual mode only.
- **Videos:** YouTube is for testing only: private, never trained on, never published.
  Dev group (test often) and locked final group (milestones only), different creators.
- **Answer keys:** one JSON per video (D16). Ada never sees them.
- **Placeholder targets** (reset after the first run): part ID ≥ 90%, flicker < 1 change/min
  on still parts, < 33 ms/frame.

## Data
| Use | Source |
|---|---|
| Training | Public datasets, license checked. First: ElectroCom61 (D18). |
| Testing the seeing | YouTube frames + your labels |
| Testing answers (later) | Scripted questions + answer key |

ElectroCom61 is stored in `~/Downloads/untrusted/electrocom61/` (inspect only; read with
`python3 -I`; never load pickles).

## Milestones
| # | Milestone | Done when |
|---|---|---|
| M1 | Skeleton | `VideoFile` + replay clock → `FakeDetector` → tracker → overlay, with `EventLog` + `Scorer`, runs end to end on a YouTube file under live rules |
| M2 | Test set | Dev + locked videos picked; ~20 frames per video labeled with own tool (built **before** any real model) |
| M3 | Detector | Trained on ElectroCom61; P-01 and P-02 scored |
| M4 | Tracker + smoothing | Flicker measured with `LabelVoter` off vs on |
| M5 | Speed | < 33 ms/frame measured per stage (ONNX, frame skipping) |
| M6 | Values | Resistor bands / markings, only when readable (D4) |
| Later | Q&A (D13 to D14), live camera, own recordings, highlighting, guidance, warnings | none |

### M1 tasks (draft)
M1 needs no YouTube video: the fake detector ignores the picture, so any short clip works
(e.g. 10 s of a desk filmed with a phone).

| # | Task | Done when |
|---|---|---|
| 1 | Repo folders, `requirements.txt` (OpenCV, NumPy, aiohttp) | Structure exists, packages installed |
| 2 | Data records (`Frame`, `Detection`, `Track`, `Scene`) | Each can be created and printed |
| 3 | `Clock` (Real + Fake) | Fake clock steps by hand in a test |
| 4 | `VideoFile` with replay clock | Right frame for a given time; never a future frame; dropped frames counted |
| 5 | `Preprocessor` (resize; simple steadiness + blur scores) | Scores differ on a still vs shaky clip |
| 6 | `FakeDetector`, `FakeTracker` | Fixed boxes and tags come out |
| 7 | `Overlay` + `WebView` (page + WebSocket) | Browser page shows the playing video with boxes; play/pause works |
| 8 | `EventLog` | JSON Lines file with per-stage ms for every frame |
| 9 | `Assistant` wires the fast loop | A whole file plays under live rules |
| 10 | `Scorer` (speed part) | Prints ms per frame and dropped frames from the log |

Display for M1: the browser page (D24). The chat panel shows "coming later" until question
answering is unparked.

### M3 tasks (draft, 2026-12-11)
| # | Task | Done when |
|---|---|---|
| 1 | Group split of ElectroCom61 (D31), `experiments/part3_detector/make_split.py` | train/valid/test lists written; 0 valid/test images with a twin in train |
| 2 | `LabelMapper`: 61 ElectroCom61 classes → our kinds | every class mapped; unmapped ones go to `other` |
| 3 | Decide starting weights (see open question) and install Ultralytics, pinned | decision recorded; `pip` install works |
| 4 | Train a small YOLO on the Mac (Colab if too slow, D28) | weights saved, training curves kept |
| 5 | Scorer, detection part: IoU ≥ 0.5 matching, `ignore` boxes, per kind, per video type | tested on a made-up key |
| 6 | Score P-04 (official vs group-split test) and P-01 (own test vs our 9 videos) | both written as HELD/MISSED |

## Open questions
- *(Decided: D46, 2026-12-13.)* Display clutter (raised 2026-11-25 on `mit_sp2`, many LED tags overlapping): idea D36 = parts stay separate in data, but on screen same-kind neighbours are grouped ("LED ×10"), small parts get no text, only the focused part gets a full tag, side panel lists all; page draws boxes from JSON. To discuss later, before M4.
- *(Decided: D41, from scratch.)* **Starting weights for YOLO (M3 task 3):** Ultralytics' pretrained weights come as `.pt` files, which are pickles (loading one can run code). D21 allows only code-free formats or `weights_only=True`. Options: train from scratch (no pickle, but weaker with ~1,500 images), or find the same weights in a code-free format from an official source. To decide before training.
- Power meter and clamp meter as tool kinds (raised 2026-12-11 on `bigclive_20200609`): kept as `ignore` for now (D39), because Ada has no tool training data and the kind would only add a zero score. When a tool dataset is found, add them if it has them; their frames already have `ignore` boxes, so relabeling is quick.

## To verify
| Item | Status |
|---|---|
| Tag letters RV, BT, LS, M | From memory; check against IEEE 315 / ASME Y14.44 |
| `Capacitor-10mf` / `470mf` mean µF | Assumption; check the dataset README |
| ElectroCom61 license: MIT (Mendeley, seen by Bank) vs CC BY 4.0 (`data.yaml`) | Record both; credit both pages and the paper |
| Variance of the Laplacian as a blur measure (Preprocessor quality) | From memory; find a citation before the write-up |
| Benchmarks mark unclear regions as difficult/crowd (basis for D34 `ignore`) | From memory; cite before the write-up |
| IoU ≥ 0.5 is a common detection cut-off | From memory; find a citation before the write-up |
| iPhone as Mac camera | Not checked; before the live-camera milestone |
| Mac RAM = 8 GB | Run `sysctl -n hw.memsize` |
