# Ada: what I'm learning

Part 1 is the learning log: what we tried, what happened and what it taught, step by step. Part 2 is the topic plan
from the start of the project. Numbers come from PROGRESS.md (P = prediction, K = check).

## One page summary (2026-12-26)
**Where it stands.** On the first bench test (42 frames, 6 clips, 667 parts) the detector now names 38.4% of the parts right. When it shows a
box it is right 82.1% of the time, with 0.98 invented boxes per frame. At the start it was 22.2% and 0.55 invented. On the second test, with new
scenes (52 frames, 7 clips, 329 parts), it names 29.8% and is right 72.6% of the time; the starting model named 10.9%. The aim of 80 to 90% was
not reached. Resistors are still 0 of 50 on the second test.
**When someone marks a part with a box, Ada names 82.4% right on the second test, and 85.7% have the right name among the best two** (P-73, exact boxes).
That is a different and easier task than finding every part live, so the two scores must not be mixed.
Goals 2 and 3 have code ready, but no measurement on the Mac yet.

**The five lessons that mattered most**
1. **Look at the labels before changing the model.** In one set, half of the small parts had no usable label (K-45). Correcting
   labels gave 31.5%; the same training on the old labels gave 25.0% (P-47, P-52).
2. **Test on pictures like the real use.** Our models got 92 to 94% on clean photos and 7 to 11% on real video (K-26).
3. **Sort the mistakes.** 240 of the 667 parts are under 20 px as the model sees them, and few of those are named right. Even a
   perfect score on all other parts would stop near 64% (K-47).
4. **Write the pass rule first.** P-55 missed by one part and P-57 was the best score yet but still MISSED. Without the rule, both would
   have been called wins.
5. **Know the noise.** The test has only six clips, so a few points can be luck. That is why several gains here are called unclear.

**What I would do differently.** Check a sample of labels by eye on day one. Build a larger test with more
public clips, filmed at the distance Ada is meant for and with no clip holding half of the parts. Keep a practice set larger than 23 pictures.

**What next.** (1) Run the three Mac tests: P-59, P-50 and P-51. (2) Find and label public pictures with
resistors on perfboard, switches, buzzers and transistors: the new test shows they are missing. (3) Label more public pictures in general, since more different pictures helped and more views of the same ones did not.

## Decision trail
One line per decision, in order.

| Date | Decision | Because |
|---|---|---|
| 2026-12-18 | Add public bench photos instead of a bigger model | Every model stuck at 7 to 11% on the old 9 videos (P-32, P-33) |
| 2026-12-18 | Judge by a new test that looks like bench work | The old videos hid the gain: 7.2% to 22.2% on the bench test, 9.1% to 11.2% on the old one (K-30) |
| 2026-12-18 | Stay with YOLO11s, not YOLOE | About the same bench score, 22.2% and 21.4% (K-30) |
| 2026-12-19 | Label the dense pictures properly on full size images | 30 easy, quickly boxed pictures added nothing measurable (P-37) |
| 2026-12-22 | Check the data and settings before using GPU time on P-38 | The first Kaggle try failed for a reason nobody wrote down, and the records disagree about the baseline (K-42) |
| 2026-12-22 | Score all six commons_s checkpoints too | The baseline had one try, the newer runs six (P-46) |
| 2026-12-24 | Choose settings on a practice set, not on the bench test | A test used for choosing stops being an honest test (P-47) |
| 2026-12-24 | Keep commons_s in use | More training on 152 pictures missed its bar and invented three times as many boxes (P-47) |
| 2026-12-24 | Do not adopt the blend | A gain of 2.7 points is inside the noise (P-48) |
| 2026-12-24 | P-38 stays next | The small run overfitted; P-38 has the same new pictures plus thousands of others |
| 2026-12-24 | Fix one word and rerun P-38, with a 960 px twin on the spare GPU | The first try named the wrong data file (K-44); the second GPU was idle (P-49) |
| 2026-12-24 | Add steadier tags as a switch, off by default | Repeated tags fell 60% in a simulation; real video has to confirm it (P-50) |
| 2026-12-24 | Look at every training label before changing the model again | A picture showed boxes beside the resistors (K-45) |
| 2026-12-24 | Retrain with corrected labels, everything else the same | One change at a time shows what the labels were worth (P-52, P-53) |
| 2026-12-25 | p52_final becomes the best model, to be tried live by Bank | 31.5% on the bench test against 22.2% (P-52, held) |
| 2026-12-25 | Offer the 960 px model too, let live speed decide | 34.3% against 31.5%, but the lead is inside the noise and it is slower (P-54) |
| 2026-12-25 | Label 59 more pictures | Correct labels had given the largest gain (P-55, missed by one part) |
| 2026-12-25 | Stop training longer, look at part size | Same score twice at 960 px (P-56, missed); a third of the test is tiny (K-47) |
| 2026-12-25 | Look at zoomed quarters too | Best score, 36.0%, but over the limit for invented boxes (P-57, missed) |
| 2026-12-25 | Drop training on zoomed crops | Did not pass on the practice set (P-58), so it never reached the bench test |
| 2026-12-25 | Show parts from 0.6 instead of 0.4 | 87.3% of shown boxes right on the bench test (P-60, held) |
| 2026-12-25 | Add a second model and a one second average as switches | More parts named with no more wrong boxes (P-62 on the bench test, P-61 in simulation) |
| 2026-12-25 | Build a second test from public videos | One far clip held half of the first test (K-48, K-49); the score there is lower (P-63) |
| 2026-12-25 | Use the pair trained with lesson photos | Better on the new test, no change on the old one (P-64, held) |
| 2026-12-25 | Try one model with averaging first for live video | Two models did no better on the same simulated clips (P-65) |
| 2026-12-26 | Use the pair trained with soldered boards | Best on both tests (P-66, held), though resistors did not improve |
| 2026-12-26 | Let the user mark a part, and let two models name it | Finding was the weak step. 66.9% named right (P-68, held) against 29.8% live |
| 2026-12-26 | Train the upper detector layers on cut-out parts | 66.9 to 72.6% on the second test (P-71; one of three guesses missed) |
| 2026-12-26 | Show whether Ada is sure or guessing | Sure is right on 89.4% of 558 test parts; a short list for qwen missed (P-72) |
| 2026-12-26 | Use DINOv2-small as the eyes for naming | Side by side 84.7 against 72.6% on practice, 82.4 against 72.6% on the second test (P-73, held) |
| 2026-12-26 | Keep the live labels as they are | DINOv2 names for faint boxes (P-74) and a DINOv2 finder (P-75) both missed their rules |
| 2026-12-27 | Name sure parts at once, ask qwen only for guesses | 0.07 s against about 5 s on the Mac, and qwen could not change those names (P-76) |
| 2026-12-27 | Faster question for qwen is an option, not the default | 4 parts fewer right on the second test, just outside the rule (P-77) |
| 2026-12-25 | Do not label the last leftover pictures | About 20 are usable; 59 gave about 2 points, so the gain would be inside the noise |
| 2026-12-25 | Put zoom in the app, off by default | Best measured score, but about four times slower on a CPU (P-59 decides) |

# Part 1: learning log

## Step 1 (2026-12-22): reading the records before training
**What we tried and why.** Before spending two hours of GPU time on P-38, we read the notebook against the saved score
files. The idea: a training run only answers a question if we know exactly what it is compared with.

**What we predicted.** Nothing for the reading itself, because no experiment was run. It led to P-46, written before its run.

**What happened.**
- P-36, listed as open, was already scored: MISSED.
- By the records, commons_s learned from 103 first pass pictures, not the 84 re-checked ones named later. Not settled yet.
- commons_s was tested at one checkpoint and the newer runs at six.
- On the bench test, commons_s finds 158 of 667 parts and names 148 of those 158 correctly (94%). It finds 6 of 194
  resistors.

**What it led to.** A check script to run on the Mac before Kaggle (`tools/check_p38.py`), a fairer baseline (P-46), and
a sharper question for whatever follows P-38: how do we get small parts *found*?

**What to take away.**
1. *Split a score into its stages.* "22% named right" sounds as if Ada confuses parts. She does not: when she finds a
   part she nearly always names it right. She misses the part altogether. Those two problems need different fixes, and
   the headline number cannot tell them apart.
2. *Give both sides the same number of tries.* Roll one die, then roll six and keep the highest: the six will usually
   win although the dice are the same. Keeping the best of six checkpoints works the same way.
3. *Change one thing at a time.* If a new run has new pictures and also cleaner old labels, a better score cannot say
   which one helped. The extra run that separates them is called a control.

**New words.**
- **Domain gap:** the drop in score when a model meets pictures unlike its training pictures. Ours: about 92% on
  ElectroCom61 photos, about 22% on bench video.
- **Fine tuning:** carrying on training from a model that already learned something, instead of from random numbers.
- **Epoch:** one pass over all the training pictures.
- **Checkpoint:** a copy of the model saved during training. We save one every 5 epochs, plus the "best" one.
- **Bench test (a locked test set):** pictures with an answer key, never used for training, and not changed after scoring.
- **Found and named right:** found means a box overlaps the true part by at least half (IoU 0.5); named right means the
  kind is correct too.
- **IoU (intersection over union):** the shared area of two boxes divided by the area they cover together. 1 is a perfect
  fit, 0 is no overlap.
- **Baseline:** the result a new idea has to beat.
- **Control:** a run that differs in only one thing, so the difference in score can be blamed on that thing.
- **Noise:** how much a score moves when nothing important changed. On our bench test, about 5 points, which is our own
  estimate from 42 frames.

## Step 2 (2026-12-24): the same score on another machine (K-43)
**What we tried and why.** Before training elsewhere, we scored commons_s there. If the number differed, no later
comparison would mean anything.

**What we predicted.** 22.2% again. This was a check, not a numbered prediction.

**What happened.** 148 of 667, the same as on the Mac, and the same on every clip.

**What it led to.** Scores from both machines can be compared.

**What to take away.** *Reproduce the baseline before trying to beat it.* It is the cheapest way to find a broken setup.

## Step 3 (2026-12-24): more training on the bench style pictures only (P-47, MISSED)
**What we tried and why.** Full training needs a GPU. The new information is only 68 pictures, so we continued from
commons_s on the 152 Commons pictures alone, at two picture sizes. We thought the dense pictures would teach resistors.

**What we predicted.** At least 32% on the practice set, 960 px at least 3 points better than 640 px, and at least 27.2%
on the bench test (P-47).

**What happened.** All three missed. Bench test 25.0%, with 1.81 invented boxes per frame instead of 0.55. Resistors did
improve, from 6 to 26 of 194. On its own training pictures the model rose from 51% to 75%, but on the practice set it
stayed near 22%.

A mistake on the way: the first start updated the model only about twice per epoch, because the library collects 64
pictures before each update. It was stopped before any score was seen.

**What it led to.** commons_s stays. P-38 looks more worthwhile, because its thousands of other pictures work against
exactly this problem.

**What to take away.**
1. *Learning is not the same as memorizing.* Compare the score on training pictures with the score on new ones. Both low:
   the model has not learned enough. High on training and low on new ones: it memorized. Ours memorized.
2. *The best of many tries is partly luck.* One epoch scored 31% while the epochs next to it scored 19% and 20%. We had
   promised to take the best epoch, so we did, and the bench test gave 25%. A steadier rule would average epochs.
3. *A score can rise for a bad reason.* Drawing many more boxes finds more parts and invents more too. Always read "named
   right" and "invented" together.

**New words.**
- **Overfitting:** doing well on training pictures and poorly on new ones.
- **Practice set (also called dev or validation set):** labeled pictures kept out of training and used to choose settings.
  Ours has 23 pictures by 14 authors who appear nowhere in training.
- **Confidence threshold:** the model gives each box a score from 0 to 1; boxes under the threshold are thrown away. We
  score at 0.25. Lowering it finds more parts and invents more.
- **Precision:** of the boxes the model drew, the share that is right.
- **Learning rate:** how big a step the model takes at each update.
- **Batch:** the pictures the model looks at together before an update.
- **Bootstrap interval:** draw the test clips again and again at random and see how much the result moves. If the range
  includes zero, the gain may be nothing.

## Step 4 (2026-12-24): blending the old and new model (P-48, held on practice, not adopted)
**What we tried and why.** The new model learned resistors but got jumpy. A paper on image classifiers (Wortsman et al.,
2021) mixes the numbers inside the old and the new model. It costs no training, so it was worth a try.

**What we predicted.** At least 26% on the practice set, with no more invented boxes than commons_s (P-48).

**What happened.** 26.1% at a mix of 75% new and 25% old, so it held by a single part. Bench test: 24.9%. Resistors rose from
6 to 29 of 194, but LEDs, chips and one whole clip got worse.

**What it led to.** Not adopted: a gain of 2.7 points on six clips may be noise.

**What to take away.** *"Held" and "useful" are different questions.* A prediction can pass on the practice set and still
not justify a change. Decide with the test that matters, and with its noise in mind.

**New words.**
- **Weights:** the millions of numbers inside a model that training adjusts.
- **Weight blending:** taking a weighted average of two models' numbers. It only makes sense when one model was trained
  from the other.

## Step 5 (2026-12-24): why the first Kaggle run failed (K-44)
**What we tried and why.** We read the failed run's log before running anything again.

**What happened.** It stopped after 61 seconds. The command asked for `kinds_commons2`, but the uploaded data was
`kinds_commons3`.

**What it led to.** P-38 was restarted with the right name. Kaggle gives two GPUs and P-38 uses one, so the same training
at 960 px runs beside it (P-49).

**What to take away.** *Write down the error, not only that it failed.* The reason was one word in a log, and it cost four
days.

## Step 6 (2026-12-24): steadier labels, tested on simulated clips (P-50s, missed, but useful)
**What we tried and why.** When the detector loses a part for a second, Ada gives it a new name when it returns. We let
faint boxes keep a label alive (an idea from ByteTrack, Zhang et al., 2021), and we let a returning part take back its old
tag.

**What we predicted.** 40% fewer new tags per minute, and at most 5 points more wrong labels (P-50).

**What happened.** 24% fewer new tags, so the 40% missed. Wrong labels stayed level (28.1% to 28.4%). Repeated tags of the
same part fell from 35 to 14.

**What it led to.** A `--steady` switch, off by default. Real video decides.

**What to take away.**
1. *A metric can have a floor.* 60 of the 143 new tags were simply each part's first tag. No tracker can remove those, so
   "40% fewer" was never within easy reach. Tags per true part (1.68 to 1.33, best possible 1.0) shows the gain better.
2. *Use two thresholds instead of one.* It takes strong evidence to start a label and only weak evidence to keep it. A
   room thermostat does the same so that it does not switch on and off all the time. This is called hysteresis.
3. *Simulate when you cannot measure, and say so.* In the simulated clips we know the truth in every frame, but a
   simulation can only rule an idea out or make it worth a real test.

**New words.**
- **Tracker:** the part of the program that decides which box in this frame is the same part as in the last frame.
- **Tag:** the name a part keeps while it is tracked, such as R1.
- **Hysteresis:** needing more evidence to switch on than to stay on.
- **Occlusion:** something, such as a hand, covering the part.

# Part 2: topic plan

**How this file works:** I write notes on each topic, and the finished entry goes here as
`L-xx`. Until then, this file is the plan of what I'll learn, in build order.

Status: ⬜ not started · 🟨 in progress · ✅ notes written

## Step 7 (2026-12-25): the labels were the problem (K-45, P-52, HELD)
**What we tried and why.** Every change to the model had given small or doubtful gains. So we drew the training labels on
all 152 Commons pictures and looked at them. Many boxes sat beside the part, and many parts had no box. We corrected the
labels, then repeated an earlier run (P-47) with nothing else changed.

**What we predicted (P-52).** At least 8 points more on the practice pictures, and at least 27.2% on the bench test.

**What happened.** HELD on both: +8.7 points on practice, and **31.5%** on the bench test (210 of 667 parts, was 148). Named
resistors went from 6 to 36 of 194. One of six clips got worse, and invented boxes rose from 0.55 to 1.36 per frame.

**What it led to.** The full training runs again on Kaggle with the corrected labels (P-53), and 960 px training gets a fair
second try (P-54).

**What to take away.**
- *Label noise* means wrong answers in the training data. Here it had two forms: shifted boxes and missing boxes.
- A missing box is not neutral. The model is told "nothing here", so it learns to stay silent about that part.
- In round 1, 202 of 394 small parts (51%) had no usable label. No setting can make up for that.
- Our practice pictures had the same wrong labels, so some earlier practice scores were misleading too.
- Look at a sample of labels drawn on the pictures before the first training, not after ten.

## Step 8 (2026-12-25): bigger training pictures (P-54, HELD, with a warning)
**What we tried and why.** Small parts have few pixels at 640. We repeated the P-52 training at 960 px.

**What we predicted.** At least 3 points more on the practice pictures than P-52's 32.8%.

**What happened.** 40.8% on practice, so HELD. The model also reported more boxes that were not parts. At about the same
number of invented boxes, both sizes were close (33.7% and 34.8%). On the bench test it reached **34.3%** (229 of 667), our
best score, with invented boxes no higher than before.

**What it led to.** Two usable models: 640 px (faster) and 960 px (slightly better score). The Mac has to show whether 960 px
is fast enough live. The app got an `--imgsz` option and can open our numbers-only files.

**What to take away.**
- *Confidence threshold*: the cut below which a box is not shown. Lower it and more parts are found, but more are invented.
- So "parts named right" alone can be raised by a bolder model. Compare two models at the same number of invented boxes.
- Our pass rule forgot this. A good rule names both numbers.

## Step 9 (2026-12-25): more pictures, then a look at what is missed (P-55, P-56, P-57, K-47)
**What we tried and why.** Correct labels had helped most, so we labeled 59 more pictures and trained at 640 and 960 px. When the
score stopped moving, we sorted the missed parts by size. Then we let the model also look at four zoomed quarters.

**What we predicted.** P-55: 33.5% on the bench test. P-56: 36.0%. P-57: 36.4%, each with at most 1.5 invented boxes per frame.

**What happened.** All three MISSED. P-55: 33.4%, one part short. P-56: 34.3%, no change. P-57: **36.0%**, the best score so far,
with 1.62 invented. The practice score rose much more (32.8 to 42.1% with the new pictures).

**What it led to.** 240 of 667 test parts are under 20 px as the model sees them, and it gets 7% of those. Next is training on
zoomed crops.

**What to take away.**
- When a score stops moving, sort the mistakes before training again. Size explained it in one table.
- *Slicing* means running the model on enlarged pieces of a picture. It helps small parts, but costs five looks per frame.
- Practice pictures and test clips can differ: +9 points on one, +2 on the other. Our test has far more tiny parts.
- Confirm that a long job has started. One wrong restart cost 45 minutes, and a machine restart cost another hour.

## Step 10 (2026-12-25): train on zoomed crops (P-58)
**What we tried and why.** Zooming helped at test time, so we also trained on 258 zoomed quarters of the same pictures.

**What we predicted.** At least 38.0% on the bench test, after first matching 47.6% with 2.70 invented on the practice set.

**What happened.** MISSED at the first gate: 45.5% with 2.39, or 48.1% with 3.09. The bench test was not used.

**What it led to.** Back to more different pictures, not more views of the same ones.

**What to take away.**
- Cropping a picture gives a new view, not new information. The parts, the light and the mislabels stay the same.
- A *gate* is a cheap test that must be passed before the expensive one. It keeps the bench test honest, since every extra look at
  it makes a lucky score more likely.

## Step 11 (2026-12-25): show only the surer guesses (P-60, HELD)
**What we tried and why.** Bank asked to leave out unsure guesses. We raised the cutoff from 0.25 (0.45 for quarters) to 0.6.

**What we predicted.** At least 82% right when shown, and at least 27% of all parts named right.

**What happened.** HELD: 87.3% right when shown, 30.9% of all parts named. Without the one easy clip it is 78.5% right when shown.

**What it led to.** The app now shows parts from 0.6.

**What to take away.**
- *Precision* is the share of shown boxes that are right. *Recall* is the share of real parts that were found and named.
- A cutoff trades one for the other. The model did not get better; it speaks less often. Always report both numbers.

## Step 12 (2026-12-25): two models, and many frames (P-61, P-62, both HELD)
**What we tried and why.** The higher cutoff hid parts the model was a little unsure of. We looked for a second opinion: another
model, or the same model over many frames.

**What we predicted.** Two models: at least 33.0% named with 85% right when shown. Many frames: 3 points more parts covered.

**What happened.** Two models: 34.0% named, 87.6% right when shown. Many frames, in simulated clips: 33.3% covered against 29.5%, with no
more wrong boxes.

**What it led to.** Two switches in the app, `--second` and `--evidence`. Speed and real video decide which one stays.

**What to take away.**
- *Fusion* means combining the answers of several models. Two models rarely invent the same box, but often agree on a real part.
- One unsure guess is weak evidence. The same guess for a whole second is stronger.
- The cost is time: a second model has to run on every frame.

## Step 13 (2026-12-25): a new test, and a lower score (K-49, P-63, P-64)
**What we tried and why.** Half of the old test came from one far view. We built a second test from public videos at working distance, then
trained on 36 photos from Arduino lessons.

**What we predicted.** New test: at least 35%. After training on the photos: at least 22%.

**What happened.** The new test gave 18.9% (MISSED), against 11.7% for the model from the start. With the lesson photos: 24.6% (HELD).
The old test stayed the same: 34.6%.

**What it led to.** Both tests are reported from now on. No resistor in the new test is found yet, so that is the next thing to label.

**What to take away.**
- *Generalization* means working on scenes the model has never seen. A new test by new people measures it best.
- A test you look at often becomes familiar. A fresh one can bring the number down without the model getting worse.
- Read the whole notebook before choosing test clips. One episode had been used in training and nearly got in.
- With few clips, 3 parts in a small clip can move the average by 4 points. Look at the parts too.

## Step 14 (2026-12-25): better without training? (P-65)
**What we tried and why.** Ada has a weak guess with the right name for 41.9% of the parts on the new test, but shows 23.7%. We averaged
guesses over a second of video, now with two models.

**What we predicted.** At least 3 points more parts, with no larger share of wrong boxes.

**What happened.** HELD, just: 32.0% against 28.8% in simulated clips. On the same clips one model with averaging did as well as two.

**What it led to.** One fast model with averaging is the first thing to try live. Resistors and switches still need training pictures.

**What to take away.**
- Count what the model at least suspects. That is the *ceiling* for every trick that only chooses among its guesses.
- A gain on still pictures does not have to carry over to video. Test the way it will be used.
- When a result looks odd, compare again on exactly the same frames. The first comparison had a different frame rate.

## Step 15 (2026-12-26): soldered boards (P-66, K-52)
**What we tried and why.** Resistors and switches were almost never found on the new test, so we collected pictures of soldered boards. Only
32 of 227 were usable, with 367 parts.

**What we predicted.** At least 26% of parts on the new test, no loss on the old one, and about 3 of 50 resistors.

**What happened.** HELD: 23.7 to 29.8% on the new test, 34.6 to 38.4% on the old one. But resistors stayed at 0 of 50. Most of the gain is LEDs.
More boxes are invented too.

**What it led to.** A new best pair. The next pictures should show resistors and switches at an angle, on perfboard and among wires.

**What to take away.**
- A total can go up while the part you aimed at does not move. Always look at the count for each kind.
- 99 of the 121 resistors were seen straight from above on one person's boards. The model learned that view, not resistors in general. This is *domain
  shift*: training pictures that differ from the real use.
- Paint a part grey when you cannot name it. Leaving it unlabeled teaches the model that it is background.

## Step 16 (2026-12-26): point at a part (P-67 to P-70)
**What we tried and why.** Bank said a few points per night was too slow. We counted where the score is lost: finding parts is hard, but a faint box was
already on 57% of them. So we tried naming apart from finding: first qwen alone, then qwen plus a very small model of our own.

**What we predicted.** qwen alone at least 55% (P-67). Both together at least 60% (P-68). Sloppy boxes cost at most 5 points (P-69). Shrinking the live picture
costs at least 5 points (P-70).

**What happened.** qwen alone: MISSED, 49.8%. Together: HELD, 66.9%, and 33 of 50 resistors. Sloppy boxes: HELD, 0.5 and 4.3 points. Shrinking: MISSED, only 3.1
and 1.2 points.

**What it led to.** `ada.run --point`: drag a box on the video and Ada writes the name.

**What to take away.**
- Look at *what* a model answers when it is wrong. qwen said "potentiometer" 118 times on a test without any. Ignoring that one word made it useful.
- Two models that make different mistakes are worth more together than either alone.
- *Transfer learning*: the small model uses what our big model already learned to see, so it trains in 2 minutes and not 3 hours.
- Changing the task can help more than changing the model.

## Step 17 (2026-12-26): refining the naming (K-53, K-54, P-71)
**What we tried and why.** First a bigger practice set (884 parts), because 187 were too few. Then more inputs, then 2952 labeled parts from older datasets, then training
the upper layers of our detector on cut-out parts.

**What we predicted.** At least 69% and 79% (best two) on the second test, at least 70% on the first.

**What happened.** 72.6% and 79.6%: held. The first test gave 67.8%: missed. Rare kinds did not get better.

**What it led to.** The new model is in the app. We also found that the boxes of one old dataset are in the wrong place.

**What to take away.**
- *Cross-checking* (cross-validation): split the practice pictures in 5 groups, train on 4, check on the fifth, and rotate. Every part gets checked once.
- More data only helps if it looks like the real use. 220 clean photos of transistors did not help to name transistors on a board.
- Always draw the labels on the pictures. It took one picture to see boxes that had been wrong for two weeks.

## Step 18 (2026-12-26): turned labels, a short list, and "sure" (K-54, K-55, P-72)
**What we tried and why.** 178 of 266 breadboard pictures had labels turned by 90 degrees or more. We fixed them and added them to the naming model. Then we gave qwen a short list for the parts
our model is unsure of.

**What we predicted.** Short list: at least 75% on the second test and 71% on the first.

**What happened.** The fixed pictures did not help naming (74.7 to 73.8% on practice). The short list gave 70.8% (missed, and lower than the 72.6% we had) and 71.1% (held).

**What it led to.** The app keeps the older question. New: Ada says when it is sure. On both tests together, sure was right on 499 of 558 parts.

**What to take away.**
- *Calibration*: how well a model's own "how sure" number matches how often it is right. Ours is useful: sure means about 9 in 10.
- A gain on practice (5 points) can be gone on the real test. That is why the rule is written first.
- Every time you score the same test, it gets a little less honest.

## Step 19 (2026-12-26): better eyes (P-73)
**What we tried and why.** Three tries with more pictures and better questions had given little. So we kept everything the same and changed only the eyes: DINOv2-small from Meta in place of the
inner layers of our own detector.

**What we predicted.** At least 4 points better on practice, at least 75% on the first test and 78% on the second.

**What happened.** 12.1 points better on practice (72.6 to 84.7%). 78.3% on the first test and 82.4% on the second. All held. "Ada is sure" was right on 506 of 526 test parts.

**What it led to.** DINOv2 is in the app. Our own part is still the small naming model, trained on our labels.

**What to take away.**
- *Foundation model*: a model trained once on a huge number of pictures, without labels, that others build on. It sees better than anything we could train from 279 pictures.
- *Fair comparison*: change one thing and keep the rest the same. That is why we know the gain comes from the eyes.
- When several fixes in a row give nothing, look for the part of the system none of them touched.

## Step 20 (2026-12-26): the new eyes on live labels (P-74, P-75)
**What we tried and why.** DINOv2 was so good at naming marked parts that we let it name the detector's faint boxes, with a judge that decides which to show. Then we trained a small finder on it.

**What we predicted.** Live labels: at least 43% on the first test and 36% on the second. Finder and detector together: a box on at least 80% of practice parts.

**What happened.** Live labels: 38.7% and 35.9%, both missed, the second by one part. Together with the finder: 77.0%, missed (the detector alone 67.8%).

**What it led to.** The app keeps its live labels. Marking a part stays the main way to use Ada.

**What to take away.**
- Finding and naming are two different jobs. Better naming cannot fix a part that has no box.
- *Class imbalance*: when one kind of example has far more cells than another, the model learns only the big one. Weighting every part the same fixed it.
- A result far worse than expected is a reason to look for a mistake first, before believing it.

## Step 21 (2026-12-27): speed (P-76, P-77)
**What we tried and why.** Marking a part should feel quick. We measured first, then skipped qwen when Ada is sure, and tried three faster ways to ask qwen.

**What we predicted.** Our model under 0.3 s and qwen 2 to 5 s. A faster way under 3 s, with at least 82% on the first test and 81% on the second.

**What happened.** 0.07 s and 4.85 s: held. The faster way took 2.7 s and got 81.0% and 81.2%: missed on the first test.

**What it led to.** Sure names appear at once. The faster question is an option.

**What to take away.**
- Measure before making something faster. Our own model needed no work at all.
- *Prompt caching*: words that stay the same go first, so the computer can reuse the work from the last question.
- Times drift when a computer runs for an hour. Compare ways in turns, not one after the other.

## Learning plan

### Now: before M3 (data)
| ID | Topic | What I'll be able to do | Status |
|---|---|---|---|
| L-01 | Train / validation / test split | Explain what each split is for and why the test set is touched rarely | 🟨 |
| L-02 | Data leakage | Spot leakage (near-duplicates, same scene, same creator) and fix it by splitting by group | 🟨 |
| L-03 | Licenses for data | Tell CC BY, CC BY-NC, CC0 and MIT apart; know what attribution I owe | ⬜ |

### M1: skeleton
| ID | Topic | What I'll be able to do | Status |
|---|---|---|---|
| L-04 | Classes, interfaces and composition in Python | Write an interface (abstract class) with a real and a fake version | ⬜ |
| L-05 | Fakes and unit tests | Test one class alone with known input and output | ⬜ |
| L-06 | Threads and locks | Run two loops at once and share data safely (snapshot under a lock) | ⬜ |
| L-07 | Real-time video basics | Explain frame rate, the 33 ms budget, frame dropping, and why no look-ahead | ⬜ |
| L-08 | Logging with JSON Lines | Write events in Ada and read them back in the scorer | ⬜ |

### M2: test set
| ID | Topic | What I'll be able to do | Status |
|---|---|---|---|
| L-09 | How images are stored | Explain pixels, color channels (RGB vs BGR), resolution, aspect ratio | ⬜ |
| L-10 | Bounding box formats | Convert between corner, center and normalized (YOLO-style) boxes | ⬜ |
| L-11 | Making an answer key | Label consistently; know why random frames beat hand-picked ones | ⬜ |

### M3: detector
| ID | Topic | What I'll be able to do | Status |
|---|---|---|---|
| L-12 | How an object detector works | Explain backbone, boxes, class scores, confidence threshold, NMS | ⬜ |
| L-13 | Training basics | Explain loss, epochs, learning rate, augmentation | ⬜ |
| L-14 | Overfitting and generalization | Read train vs validation curves; know when to stop | ⬜ |
| L-15 | Transfer learning | Explain why starting from a pre-trained model needs less data | ⬜ |
| L-16 | Detection metrics | Compute IoU, precision, recall; explain mAP and our found / named / missed / invented | ⬜ |
| L-17 | Domain shift | Explain why a model good on one kind of picture drops on another (P-01) | ⬜ |

### M4: tracking and smoothing
| ID | Topic | What I'll be able to do | Status |
|---|---|---|---|
| L-18 | Tracking by detection | Match boxes across frames with IoU; handle new, lost and hidden parts | ⬜ |
| L-19 | Why labels flicker | Explain per-frame noise and how voting / smoothing over past frames fixes it | ⬜ |
| L-20 | Measuring stability | Compute flicker per minute and ID switches | ⬜ |

### M5: speed
| ID | Topic | What I'll be able to do | Status |
|---|---|---|---|
| L-21 | Profiling | Find which stage uses the time in a frame | ⬜ |
| L-22 | ONNX and running models fast | Export a model and run it outside the training framework | ⬜ |
| L-23 | Speed tricks | Smaller input size, frame skipping, running the detector every N frames | ⬜ |

### M6: reading values
| ID | Topic | What I'll be able to do | Status |
|---|---|---|---|
| L-24 | Resistor color code | Read a resistor by eye, then explain why it's hard for a camera | ⬜ |
| L-25 | Color under different light | Explain white balance and why bench lamps change colors | ⬜ |
| L-26 | Reading text in images (OCR) | Explain how chip markings could be read, and when not to trust it | ⬜ |

### Later: question answering (parked)
| ID | Topic | What I'll be able to do | Status |
|---|---|---|---|
| L-27 | Retrieval (RAG) | Explain how Ada finds the right datasheet page before answering | ⬜ |
| L-28 | Small language models on a laptop | Explain parameters, 4-bit quantization, memory needed | ⬜ |
| L-29 | Grounding and checking answers | Explain how a checker stops made-up numbers | ⬜ |

### For the study (B)
| ID | Topic | What I'll be able to do | Status |
|---|---|---|---|
| L-30 | Fair comparisons | Set up the same inputs and scoring for Ada and a general AI | ⬜ |
| L-31 | Enough test items | Explain why a few questions can't support a claim; confidence intervals | ⬜ |

### Recognising parts (added 2026-12-11)
| ID | Topic | What I'll be able to do | Status |
|---|---|---|---|
| L-32 | Parts on a mains power board | Tell electrolytic, X and Y capacitors, transformer, choke, buzzer and DIP switch apart by sight (table in the 2026-12-11 chat; practice frame `bigclive_20181108` 927.46 s) | ⬜ |

---

## Entries
*(Finished entries go here, L-01 first.)*

### Talking to Ada (D58)
| ID | Topic | What I'll be able to do | Status |
|---|---|---|---|
| L-40 | The slow loop | Explain why answers run in their own thread and why the scene is frozen at the moment asked | ⬜ |
| L-41 | Resolving references | Turn "this", "U5" and "the chip" into a specific part, and log why | ⬜ |
| L-42 | Chunking documents | Split notes and datasheets into passages that keep their source and page | ⬜ |
| L-43 | Embeddings and similarity search | Turn text into vectors and find the passages closest to a question | ⬜ |
| L-44 | RAG prompting | Give a small model only retrieved passages and make it cite them | ⬜ |
| L-45 | Grounding checks | Catch numbers and claims that are not in the passages and answer "I'm not sure" | ⬜ |
| L-46 | Evaluating RAG | Score retrieval and answers separately, so a wrong answer can be blamed on the right stage | ⬜ |
