import math
import time
import random
from collections import deque
import cv2
import numpy as np
from PIL import Image, ImageSequence
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

MODEL = "hand_landmarker.task"
CAT_GIF = ""
PET_GIF = ""
GRACE = 0.5
STABLE_NEED = 4
HISTORY = 8

W, H = 1280, 720

CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
               (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
               (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def d(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def hand_size(lm):
    return d(lm[0], lm[9]) + 1e-6


def fingers(lm):
    s = hand_size(lm)
    thumb = d(lm[4], lm[17]) > d(lm[3], lm[17]) * 1.05
    ext = [thumb]
    for pip, tip in ((6, 8), (10, 12), (14, 16), (18, 20)):
        ext.append(d(lm[tip], lm[0]) > d(lm[pip], lm[0]) * 1.05)
    return ext


def is_thumb_down(lm):
    _, idx, mid, ring, pinky = fingers(lm)
    folded = not (idx or mid or ring or pinky)
    lowest = max(lm[i].y for i in (0, 5, 9, 13, 17))
    return fingers(lm)[0] and folded and lm[4].y > lowest


def is_rock(lm):
    _, idx, mid, ring, pinky = fingers(lm)
    return idx and pinky and not mid and not ring


def is_finger_heart(lm):
    _, idx, mid, ring, pinky = fingers(lm)
    close = d(lm[4], lm[8]) < hand_size(lm) * 0.35
    return close and not (mid or ring or pinky)


def is_two_hand_heart(a, b):
    hs = (hand_size(a) + hand_size(b)) / 2
    return (d(a[4], b[4]) < hs * 0.9 and d(a[8], b[8]) < hs * 0.9
            and a[8].y < a[4].y and b[8].y < b[4].y)


def detect_gesture(hands):
    if not hands:
        return None
    if any(is_rock(h) for h in hands):
        return "disco"
    if any(is_thumb_down(h) for h in hands):
        return "rain"
    if len(hands) >= 2 and is_two_hand_heart(hands[0], hands[1]):
        return "love"
    if any(is_finger_heart(h) for h in hands):
        return "love"
    return None


def center(lm, w, h):
    xs = sum(lm[i].x for i in (0, 5, 9, 13, 17)) / 5
    ys = sum(lm[i].y for i in (0, 5, 9, 13, 17)) / 5
    return int(xs * w), int(ys * h)


def heart_pts(cx, cy, s):
    pts = []
    for t in range(0, 360, 10):
        r = math.radians(t)
        x = 16 * math.sin(r) ** 3
        y = 13 * math.cos(r) - 5 * math.cos(2 * r) - 2 * math.cos(3 * r) - math.cos(4 * r)
        pts.append((int(cx + x * s / 16), int(cy - y * s / 16)))
    return np.array(pts, np.int32)


def bgr(hue, s=255, v=255):
    hsv = np.uint8([[[hue % 180, s, v]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0])


def _sign(x):
    return 1.0 if x >= 0 else -1.0


WHITE, INK, PINK = (245, 245, 245), (30, 30, 30), (150, 60, 255)


def draw_goat(frame, bx, by, d, phase):
    # tubuh kambing 2D, d = arah hadap (+1 kanan / -1 kiri), by = garis kaki
    s = 1.15

    def P(lx, ly):
        return (int(bx + d * lx * s), int(by + ly * s))

    # kaki bergoyang menari
    for i, (lx, off) in enumerate(((-30, 0.0), (-20, 3.14), (-2, 1.57), (-12, 4.71))):
        swing = math.sin(phase * 1.4 + off) * 10
        hip, foot = P(lx, -38), P(lx + swing + 4, 0)
        cv2.line(frame, hip, foot, INK, 9, cv2.LINE_AA)
        cv2.line(frame, hip, foot, WHITE, 5, cv2.LINE_AA)
        cv2.circle(frame, foot, 5, INK, -1)
    # ekor
    cv2.line(frame, P(-40, -58), P(-54, -70), INK, 5, cv2.LINE_AA)
    cv2.circle(frame, P(-56, -72), 5, WHITE, -1)
    # badan
    cv2.ellipse(frame, P(0, -56), (int(46 * s), int(26 * s)), 0, 0, 360, INK, -1)
    cv2.ellipse(frame, P(0, -56), (int(43 * s), int(23 * s)), 0, 0, 360, WHITE, -1)
    cv2.circle(frame, P(-14, -56), 4, PINK, -1)
    # leher + kepala menghadap depan
    cv2.line(frame, P(34, -66), P(50, -96), INK, 20, cv2.LINE_AA)
    cv2.line(frame, P(34, -66), P(50, -96), WHITE, 14, cv2.LINE_AA)
    cv2.circle(frame, P(52, -100), 16, INK, -1)
    cv2.circle(frame, P(52, -100), 13, WHITE, -1)
    cv2.ellipse(frame, P(66, -98), (12, 8), 0, 0, 360, INK, -1)   # moncong
    cv2.ellipse(frame, P(66, -98), (9, 5), 0, 0, 360, WHITE, -1)
    cv2.circle(frame, P(59, -103), 3, INK, -1)                     # mata
    cv2.ellipse(frame, P(50, -116), (10, 5), -30, 0, 360, INK, -1)  # telinga
    # tanduk melengkung
    for hx in (44, 54):
        cv2.polylines(frame, [np.array([P(hx, -112), P(hx - 2, -128), P(hx - 10, -138), P(hx - 18, -140)])],
                      False, INK, 5, cv2.LINE_AA)
    # janggut
    cv2.polylines(frame, [np.array([P(60, -90), P(62, -80), P(58, -74)])], False, INK, 4, cv2.LINE_AA)


def load_gif(path, size):
    frames = []
    try:
        im = Image.open(path)
    except Exception:
        return frames
    for fr in ImageSequence.Iterator(im):
        rgba = fr.convert("RGBA").resize((size, size))
        a = np.asarray(rgba)
        bgr = cv2.cvtColor(a[:, :, :3], cv2.COLOR_RGB2BGR)
        frames.append((bgr, a[:, :, 3].astype(np.float32)[:, :, None] / 255.0))
    return frames


def blend(frame, bgr, alpha, cx, by):
    s = bgr.shape[0]
    x0, y0 = cx - s // 2, by - s
    x1, y1 = x0 + s, by
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(frame.shape[1], x1), min(frame.shape[0], y1)
    if sx0 >= sx1 or sy0 >= sy1:
        return
    bx0, by0 = sx0 - x0, sy0 - y0
    bgr = bgr[by0:by0 + (sy1 - sy0), bx0:bx0 + (sx1 - sx0)]
    alpha = alpha[by0:by0 + (sy1 - sy0), bx0:bx0 + (sx1 - sx0)]
    roi = frame[sy0:sy1, sx0:sx1].astype(np.float32)
    frame[sy0:sy1, sx0:sx1] = (bgr * alpha + roi * (1 - alpha)).astype(np.uint8)


class Effects:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.rain, self.splash, self.hearts, self.sparks = [], [], [], []
        self.stars, self.spot, self.beams = [], [], []
        self.goats = [[random.randint(200, w - 200), random.choice((-1, 1)), random.uniform(0, 6.28)]
                      for _ in range(2)]
        self.floor = 0.0
        self.cat = load_gif(CAT_GIF, 170)
        self.pet = load_gif(PET_GIF, 150)
        self.pet_actor = [random.randint(200, w - 200), random.choice((-1, 1)), random.uniform(0, 6.28)]
        self.t = time.time()
        self.flash = 0.0

    def anchor(self, hands):
        return [center(h, self.w, self.h) for h in hands]

    def tick(self, fx, hands):
        now = time.time()
        if fx == "rain":
            for _ in range(10):
                self.rain.append([random.uniform(0, self.w), random.uniform(-60, 0),
                                  random.uniform(16, 34), random.uniform(12, 30)])
            if random.random() < 0.04:
                self.flash = 0.8
        if fx == "love" and hands:
            for cx, cy in self.anchor(hands):
                for _ in range(2):
                    self.hearts.append([cx + random.randint(-50, 50), cy + random.randint(-30, 30),
                                        random.uniform(-1, 1), random.uniform(2.5, 6.0),
                                        random.randint(12, 30), random.uniform(0, 6.28),
                                        random.choice([(120, 60, 255), (200, 20, 255), (240, 105, 255),
                                                       (180, 20, 255)])])
                for _ in range(1):
                    self.sparks.append([cx + random.randint(-60, 60), cy + random.randint(-40, 40),
                                        random.uniform(1, 3), random.uniform(2, 5)])
        if fx == "disco":
            if len(self.beams) < 10:
                self.beams.append([random.uniform(0, math.tau), random.uniform(-1.4, 1.4),
                                   random.randint(0, 180), random.uniform(0.6, 1.6)])
            for _ in range(5):
                self.stars.append([random.randint(0, self.w), random.randint(0, self.h),
                                   random.randint(1, 3), random.randint(0, 359)])
            self.floor += 4
            for g in self.goats:
                g[0] += g[1] * 3.2
                g[2] += 0.32
                if g[0] < 120:
                    g[0], g[1] = 120, 1
                if g[0] > self.w - 120:
                    g[0], g[1] = self.w - 120, -1
            p = self.pet_actor
            p[0] += p[1] * 3.2
            p[2] += 0.32
            if p[0] < 120:
                p[0], p[1] = 120, 1
            if p[0] > self.w - 120:
                p[0], p[1] = self.w - 120, -1

    def _tint(self, frame, color, a):
        frame[:] = cv2.addWeighted(np.full_like(frame, color), a, frame, 1 - a, 0)

    def draw(self, frame, fx, hands):
        now = time.time()
        if fx == "rain":
            self._tint(frame, (90, 40, 20), 0.28)
            if self.flash > 0:
                self._tint(frame, (255, 255, 255), self.flash * 0.5)
                self.flash = max(0.0, self.flash - 0.12)
            for dr in self.rain:
                dr[1] += dr[2]
                dr[0] -= dr[2] * 0.22
                cv2.line(frame, (int(dr[0]), int(dr[1])), (int(dr[0] + dr[3] * 0.22), int(dr[1] + dr[3])),
                         (255, 230, 180), 2, cv2.LINE_AA)
            self.rain = [x for x in self.rain if x[1] < self.h + 40]
            for dr in self.rain:
                if dr[1] >= self.h - 4 and random.random() < 0.55:
                    self.splash.append([dr[0], self.h - 4, random.uniform(-3, 3), random.uniform(-6, -2), 1.0])
            for sp in self.splash:
                sp[0] += sp[2]; sp[1] += sp[3]; sp[3] += 0.5; sp[4] -= 0.05
                cv2.circle(frame, (int(sp[0]), int(sp[1])), 2, (255, 230, 180), -1)
            self.splash = [s for s in self.splash if s[4] > 0]

        elif fx == "love":
            self._tint(frame, (120, 60, 255), 0.14)
            for ht in self.hearts:
                ht[1] -= ht[3]
                ht[0] += ht[2] + math.sin(now * 3 + ht[5]) * 1.6
                s = ht[4]
                cv2.fillPoly(frame, [heart_pts(int(ht[0]), int(ht[1]), int(s * 1.4))], (90, 40, 140))
                cv2.fillPoly(frame, [heart_pts(int(ht[0]), int(ht[1]), s)], ht[6])
            self.hearts = [h for h in self.hearts if h[1] > -60]
            for sp in self.sparks:
                sp[1] -= sp[3]; sp[0] += math.sin(now * 5 + sp[0]) * 2; sp[2] += 0.05
                cv2.circle(frame, (int(sp[0]), int(sp[1])), int(sp[2]), (255, 255, 255), -1)
            self.sparks = [s for s in self.sparks if s[1] > -20]

        elif fx == "disco":
            hue = (now * 70) % 180
            beat = math.sin(now * 20) > 0
            # latar gradien warna
            grad = np.zeros((self.h, 1, 3), np.uint8)
            for i in range(self.h):
                grad[i, 0] = bgr(hue + i * 0.15, 220, 120)
            frame[:] = cv2.addWeighted(cv2.resize(grad, (self.w, self.h)), 0.55, frame, 0.45, 0)
            self._tint(frame, bgr(hue + 90), 0.35 if beat else 0.1)
            # laser dari bola
            overlay = frame.copy()
            bx, by = self.w // 2, 70
            for ang, spread, ahue, length in self.beams:
                a = ang + now * 1.8 * _sign(spread)
                ln = (self.h - by) * length
                x1 = bx + math.cos(a - spread * 0.15) * ln
                x2 = bx + math.cos(a + spread * 0.15) * ln
                cv2.fillPoly(overlay, [np.array([(bx, by), (int(x1), int(by + ln)), (int(x2), int(by + ln))])],
                             bgr(ahue + now * 60))
            frame[:] = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)
            # lantai kotak menari
            fs = 90; off = int(self.floor) % (fs * 2)
            for r in range(self.h - 150, self.h, fs):
                for c in range(-fs * 2, self.w + fs, fs):
                    x = c - off
                    if ((x // fs) + (r // fs)) % 2 == 0:
                        col = bgr(hue + (r * 1.2), 235, 255) if beat else (255, 255, 255)
                        cv2.rectangle(frame, (x, r), (x + fs, r + fs), col, -1)
            cv2.line(frame, (0, self.h - 150), (self.w, self.h - 150), (255, 255, 255), 3)
            # bola disko
            cv2.circle(frame, (bx, by), 34, (245, 245, 245), -1)
            for k in range(-34, 35, 9):
                dy = int(math.sqrt(max(0, 34 ** 2 - k ** 2)))
                cv2.line(frame, (bx + k, by - dy), (bx + k, by + dy), (170, 170, 170), 1)
                cv2.line(frame, (bx - dy, by + k), (bx + dy, by + k), (170, 170, 170), 1)
            for _ in range(14):
                a = random.uniform(0, math.tau); r = random.randint(0, 32)
                cv2.circle(frame, (int(bx + math.cos(a) * r), int(by + math.sin(a) * r)), 2,
                           bgr(random.randint(0, 180)), -1)
            # kilau bintang
            for st in self.stars:
                cv2.circle(frame, (int(st[0]), int(st[1])), st[2], bgr(st[3], 120, 255), -1)
            self.stars = self.stars[-160:]
            # kambing joget
            for g in self.goats:
                bounce = abs(math.sin(g[2])) * 12
                draw_goat(frame, int(g[0]), int(self.h - 46 - bounce), g[1], g[2])
            # aset pet GIF jalan kiri-kanan, tata letak sama seperti kambing
            if self.pet:
                p = self.pet_actor
                bounce = abs(math.sin(p[2])) * 12
                pb, pa = self.pet[int(now * 15) % len(self.pet)]
                if p[1] < 0:
                    pb, pa = pb[:, ::-1], pa[:, ::-1]
                blend(frame, pb, pa, int(p[0]), int(self.h - 46 - bounce))
            # kucing kicau-mania di atas kepala orang terdeteksi
            if self.cat and hands:
                top = min(p.y for lm in hands for p in lm) * self.h
                hs = np.mean([hand_size(lm) for lm in hands]) * self.w
                cx = int(np.mean([center(lm, self.w, self.h)[0] for lm in hands]))
                cb, ca = self.cat[int(now * 20) % len(self.cat)]
                blend(frame, cb, ca, cx, int(top - hs * 0.9))
            # vignette
            vg = np.zeros((self.h, self.w), np.uint8)
            cv2.ellipse(vg, (self.w // 2, self.h // 2), (self.w // 2, self.h // 2), 0, 0, 360, 255, -1)
            vg = cv2.GaussianBlur(vg, (61, 61), 0).astype(np.int16)
            frame[:] = np.clip(frame.astype(np.int16) * (0.45 + 0.55 * vg[:, :, None] / 255), 0, 255).astype(np.uint8)


def draw_hand(frame, lm, w, h):
    for a, b in CONNECTIONS:
        cv2.line(frame, (int(lm[a].x * w), int(lm[a].y * h)), (int(lm[b].x * w), int(lm[b].y * h)),
                 (80, 255, 80), 2, cv2.LINE_AA)
    for p in lm:
        cv2.circle(frame, (int(p.x * w), int(p.y * h)), 3, (60, 60, 255), -1)


LABELS = {"rain": "Jempol bawah -> HUJAN", "love": "Love -> LOVE", "disco": "Rock -> DISKO"}


def main():
    base = mpp.BaseOptions(model_asset_path=MODEL)
    opts = vision.HandLandmarkerOptions(
        base_options=base, running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.6, min_tracking_confidence=0.6)
    landmarker = vision.HandLandmarker.create_from_options(opts)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)

    effects = Effects(W, H)
    history = deque(maxlen=HISTORY)
    last_seen = {}
    t0 = time.time()
    fps, fps_t = 0.0, time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = landmarker.detect_for_video(img, int((time.time() - t0) * 1000))

        hands = res.hand_landmarks or []
        g = detect_gesture(hands)
        history.append(g)
        stable = None
        for name in ("disco", "rain", "love"):
            if sum(1 for x in history if x == name) >= STABLE_NEED:
                stable = name
                break

        now = time.time()
        if stable:
            last_seen["fx"] = stable
            last_seen["t"] = now
            if stable == "love":
                last_seen["hands"] = [center(lm, w, h) for lm in hands] or last_seen.get("hands")
        active = last_seen.get("fx") if now - last_seen.get("t", -99) < GRACE else None

        effects.tick(active, hands)
        for lm in hands:
            draw_hand(frame, lm, w, h)
        if active:
            effects.draw(frame, active, hands)

        fps = 0.9 * fps + 0.1 * (1.0 / max(now - fps_t, 1e-3)); fps_t = now
        cv2.rectangle(frame, (0, 0), (w, 56), (18, 18, 18), -1)
        cv2.putText(frame, LABELS.get(active, "Tunjukkan gestur: jempol bawah / love / rock"),
                    (16, 36), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255) if active else (200, 200, 200),
                    1, cv2.LINE_AA)
        cv2.putText(frame, f"{fps:.0f} FPS", (w - 90, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 180), 2, cv2.LINE_AA)

        cv2.imshow("Hand Effects - q keluar", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    main()
