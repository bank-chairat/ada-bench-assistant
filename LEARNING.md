# Ada: what I'm learning

**How this file works:** I write my notes somewhere else and paste them into the chat.
Claude fills in anything missing, corrects mistakes, and adds the finished entry here as
`L-xx`. Until then, this file is the plan of what I'll learn, in build order.

Status: ⬜ not started · 🟨 in progress · ✅ notes written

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
