"""Point at a part and Ada names it (P-68): the user drags a box on the video, so Ada does not have to find the part.

Two opinions are added up: a very small model of ours on top of DINOv2-small (fast), and qwen looking at the same
part (a few seconds, optional). qwen says "potentiometer" when it is unsure (P-67), so that answer adds nothing.
"""
from __future__ import annotations

import queue
import threading
import time

import cv2
import numpy as np

LAYERS = (6, 10)
QWEN_WEIGHT = 0.4      # picked on the practice pictures (P-68)
SURE = 0.70            # our own model at least this sure: right on 499 of 558 test parts (P-72)
MARGIN = 0.15
NAMES = {"resistor": "resistor", "potentiometer": "potentiometer or trimmer", "capacitor": "capacitor", "diode": "diode", "LED": "LED",
         "transistor": "transistor or voltage regulator", "chip": "chip", "inductor": "inductor or coil", "fuse": "fuse",
         "switch": "push button or switch", "battery": "battery", "buzzer": "buzzer", "motor": "motor or servo",
         "board/module": "circuit board or module", "breadboard": "breadboard", "other": "another electronic part", "none": "not a part"}
WORDS = [("none", "not a part"), ("breadboard", "breadboard"), ("board/module", "circuit board"), ("board/module", "module"),
         ("potentiometer", "potentiometer"), ("potentiometer", "trimmer"), ("transistor", "transistor"), ("transistor", "regulator"),
         ("switch", "button"), ("switch", "switch"), ("resistor", "resistor"), ("capacitor", "capacitor"), ("diode", "diode"),
         ("inductor", "inductor"), ("inductor", "coil"), ("battery", "battery"), ("buzzer", "buzzer"), ("motor", "motor"), ("motor", "servo"),
         ("fuse", "fuse"), ("other", "another"), ("LED", "led"), ("chip", "chip")]
PROMPT = ("This photo is from an electronics workbench. Look only at the thing inside the red box. What is it? Choose one:\n"
          + "\n".join("- " + n for n in NAMES.values()) + "\nAnswer with exactly one line from the list and nothing else.")


# The same question with the list sent before the picture (--quick-look, P-77): 2.7 s and not 4.1 s, 81.2% and not 82.4% on bench test v2.
QUICK_LIST = ("You name electronic parts in photos from an electronics workbench. Look only at the thing inside the red box. Choose one:\n"
              + "\n".join("- " + n for n in NAMES.values()) + "\nAnswer with exactly one line from the list and nothing else.")
QUICK_PROMPT = "What is inside the red box?"


def kind_of(answer: str) -> str:
    t = answer.lower()
    return next((k for k, w in WORDS if w in t), "none")


def cut(img, box, margin=MARGIN, size=224, angle=0.0, flip=False, gain=1.0):
    """A square cut-out around the part (box x0 y0 x1 y1), margin as a share of its longer side, gray where the picture ends."""
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0) * (1 + 2 * margin)
    m = cv2.getRotationMatrix2D(((x0 + x1) / 2, (y0 + y1) / 2), angle, size / side)
    m[:, 2] += size / 2 - np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    big, src = side / size, img
    if big > 2:                                        # soften first, or fine detail turns into noise
        k = int(big) | 1
        x, y = int(max(0, x0 - side)), int(max(0, y0 - side))
        X, Y = int(min(img.shape[1], x1 + side)), int(min(img.shape[0], y1 + side))
        src = img.copy()
        src[y:Y, x:X] = cv2.blur(img[y:Y, x:X], (k, k))
    out = cv2.warpAffine(src, m, (size, size), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
    if flip:
        out = out[:, ::-1]
    return np.clip(out * gain, 0, 255).astype(np.uint8) if gain != 1.0 else np.ascontiguousarray(out)


def features(layers, crops):
    """What our detector's inner layers say about each cut-out: the whole, and the middle half where the part is."""
    import torch
    y = torch.from_numpy(np.stack(crops)[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255
    got = []
    with torch.no_grad():
        for i, layer in enumerate(layers[:max(LAYERS) + 1]):
            y = layer(y)
            if i in LAYERS:
                c = y[:, :, y.shape[2] // 4:y.shape[2] * 3 // 4, y.shape[3] // 4:y.shape[3] * 3 // 4]
                got += [y.mean((2, 3)), c.mean((2, 3)), c.amax((2, 3))]
    return torch.cat(got, 1).numpy()


def outlined(img, box, side=448):
    """The picture qwen gets: the part with room around it and a thin red outline, as JPEG bytes."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    mx, my = max(4, (x1 - x0) * 0.5), max(4, (y1 - y0) * 0.5)
    a, b, c, d = max(0, int(x0 - mx)), max(0, int(y0 - my)), min(w, int(x1 + mx) + 1), min(h, int(y1 + my) + 1)
    if c - a < 4 or d - b < 4:
        return None
    s = side / max(c - a, d - b)
    out = cv2.resize(img[b:d, a:c], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    cv2.rectangle(out, (int((x0 - a) * s), int((y0 - b) * s)), (int((x1 - a) * s), int((y1 - b) * s)), (0, 0, 255), 2)
    return cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


def small_net(n_in, n_out):
    import torch
    return torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(n_in, 128), torch.nn.ReLU(), torch.nn.Dropout(0.4),
                               torch.nn.Linear(128, n_out))


class PartNamer:
    """Our naming model, from one numbers-only file made by tools/make_namer.py (D21: under runs/, weights_only=True).

    DINOv2-small (D62) looks at the part twice, near and with its surroundings. Our own very small model names it from that (P-73).
    """

    def __init__(self, path: str) -> None:
        import os
        import torch
        from ada.dino import Dino
        if not os.path.abspath(path).startswith(os.path.abspath("runs") + os.sep):
            raise ValueError("D21: only weights from runs/ are loaded.")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if "dino" not in ck:
            raise ValueError("this naming file is from before P-73; use the newer one")
        self.kinds, self.mean, self.std = ck["kinds"], ck["mean"], ck["std"]
        self.eyes = Dino({k: v.numpy() for k, v in ck["dino"].items()})
        self.nets = []
        for st in ck["nets"]:
            net = small_net(len(self.mean), len(self.kinds))
            net.load_state_dict(st)
            self.nets.append(net.eval())

    def name(self, img, box) -> dict[str, float]:
        """kind -> how sure, adding up to 1."""
        import torch
        from ada.dino import short
        two = np.stack([cut(img, box, MARGIN), cut(img, box, MARGIN + 0.7)])[..., ::-1].copy()
        with torch.no_grad():
            x = short(*self.eyes(torch.from_numpy(two).permute(0, 3, 1, 2).float() / 255)).reshape(1, -1)
            x = (x - self.mean) / self.std
            p = sum(n(x).softmax(1)[0] for n in self.nets) / len(self.nets)
        return dict(zip(self.kinds, p.tolist()))


def combine(own: dict[str, float], qwen: str | None) -> list[str]:
    """Kinds, best first."""
    s = dict(own)
    if qwen in s and qwen != "potentiometer":
        s[qwen] += QWEN_WEIGHT
    return sorted(s, key=s.get, reverse=True)


class Pointer:
    """Names what the user marks, in its own thread. publish gets the quick answer first and then the final one."""

    def __init__(self, namer, vision=None, background: bool = True, quick: bool = False) -> None:
        self.namer, self.vision, self.quick = namer, vision, quick
        self._jobs: queue.Queue | None = queue.Queue() if background else None
        if background and vision is not None:
            threading.Thread(target=self.warm, name="PointerWarm", daemon=True).start()
        if background:
            threading.Thread(target=self._worker, name="Pointer", daemon=True).start()

    def _ask(self, jpeg: bytes) -> str:
        return self.vision.ask(QUICK_PROMPT, jpeg, QUICK_LIST) if self.quick else self.vision.ask(PROMPT, jpeg)

    def warm(self) -> None:
        """One look at an empty picture when Ada starts, so qwen is loaded before the first mark (20 s on the Mac, P-76)."""
        try:
            t = time.perf_counter()
            self._ask(outlined(np.full((200, 200, 3), 200, np.uint8), [50, 50, 150, 150]))
            print(f"qwen is ready ({time.perf_counter() - t:.0f} s)", flush=True)
        except Exception as e:                  # Ada works without qwen
            print(f"qwen did not answer ({str(e)[:80]}). Marked parts are named by our own model only.", flush=True)

    def look(self, img, share, pid, publish) -> None:
        """share = x0 y0 x1 y1 as shares of the picture."""
        if self._jobs is None:
            self._do(img, share, pid, publish)
        else:
            self._jobs.put((img, share, pid, publish))

    def _worker(self) -> None:
        while True:
            job = self._jobs.get()
            while not self._jobs.empty():       # only the newest mark matters
                job = self._jobs.get()
            try:
                self._do(*job)
            except Exception as e:              # one bad look must not end the thread
                job[3]({"type": "pointed", "id": job[2], "error": str(e)[:200], "final": True})

    def _do(self, img, share, pid, publish) -> None:
        h, w = img.shape[:2]
        x0, x1 = sorted((min(1.0, max(0.0, share[0])) * w, min(1.0, max(0.0, share[2])) * w))
        y0, y1 = sorted((min(1.0, max(0.0, share[1])) * h, min(1.0, max(0.0, share[3])) * h))
        if x1 - x0 < 6 or y1 - y0 < 6:
            publish({"type": "pointed", "id": pid, "error": "that box is too small", "final": True})
            return
        box, t0 = [x0, y0, x1, y1], time.perf_counter()
        own = self.namer.name(img, box)
        top = max(own, key=own.get)
        # Sure: qwen adds 0.4 to one name, and the others share at most 0.3, so it cannot change this one. No need to wait for it (P-76).
        done = self.vision is None or own[top] >= SURE

        def say(best, final):
            sure = own[top] >= SURE and best[0] == top
            ms = round(1000 * (time.perf_counter() - t0))
            publish({"type": "pointed", "id": pid, "name": best[0], "second": best[1], "sure": sure, "final": final, "ms": ms})
            if final:
                print(f"marked: {best[0]} ({'sure' if sure else 'guess'}) in {ms / 1000:.1f} s", flush=True)

        say(combine(own, None), done)
        if not done:
            try:
                jpeg = outlined(img, box)
                said = kind_of(self._ask(jpeg)) if jpeg else None
            except OSError:                     # Ollama is not running: keep our own answer
                said = None
            say(combine(own, said), True)
