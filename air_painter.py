"""
╔══════════════════════════════════════════════════════════════╗
║          ✋  AIR PAINTER  —  Virtual Hand Gesture App         ║
║   Draw in mid-air using your index finger + MediaPipe        ║
╚══════════════════════════════════════════════════════════════╝

Controls:
  • Raise index finger only      → Draw (thick, smooth strokes)
  • Raise index + middle finger  → Hover / color select (no draw)
  • Move finger to top bar       → Pick color / eraser
  • [ and ]                      → Decrease / Increase brush size
  • Press  S                     → Save painting as PNG
  • Press  C                     → Clear canvas
  • Press  Q  or  ESC            → Quit

Requirements:
  pip install opencv-python mediapipe numpy
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import os

# ─── Constants ────────────────────────────────────────────────────────────────
WIN_NAME   = "AIR PAINTER"
WIN_W      = 860
WIN_H      = 640

CAM_W      = 1280       # higher res = more accurate tracking
CAM_H      = 720

TOOLBAR_H  = 100
BTN_MARGIN = 20

BRUSH_MIN  = 4
BRUSH_MAX  = 60
BRUSH_INIT = 18         # thick default
ERASER_SZ  = 55

# Kalman noise — lower R = smoother but more lag; raise Q = more responsive
KALMAN_Q   = 8e-4
KALMAN_R   = 3e-2

PALETTE = [
    ("Red",    ( 30,  30, 230)),
    ("Green",  ( 30, 200,  50)),
    ("Blue",   (220,  70,  20)),
    ("Yellow", ( 20, 210, 230)),
    ("White",  (240, 240, 240)),
    ("Eraser", (  0,   0,   0)),
]
PNAMES  = [p[0] for p in PALETTE]
PCOLORS = [p[1] for p in PALETTE]


# ─── Kalman 2-D smoother ──────────────────────────────────────────────────────
class Kalman2D:
    def __init__(self):
        kf = cv2.KalmanFilter(4, 2)
        kf.measurementMatrix   = np.array([[1,0,0,0],[0,1,0,0]], np.float32)
        kf.transitionMatrix    = np.array([[1,0,1,0],[0,1,0,1],
                                           [0,0,1,0],[0,0,0,1]], np.float32)
        kf.processNoiseCov     = np.eye(4, dtype=np.float32) * KALMAN_Q
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * KALMAN_R
        self.kf   = kf
        self.init = False

    def update(self, x, y):
        meas = np.array([[np.float32(x)], [np.float32(y)]])
        if not self.init:
            self.kf.statePre = np.array([[x],[y],[0],[0]], np.float32)
            self.init = True
        self.kf.correct(meas)
        p = self.kf.predict()
        return int(p[0][0]), int(p[1][0])

    def reset(self):
        self.init = False


# ─── Helpers ──────────────────────────────────────────────────────────────────
def finger_up(lm, tip, pip):
    return lm[tip].y < lm[pip].y

def mode(lm):
    idx = finger_up(lm, 8, 6)
    mid = finger_up(lm, 12, 10)
    return ("draw" if idx and not mid
            else "hover" if idx and mid
            else "none")

def interp_pts(p1, p2, gap=2):
    """Dense interpolation so fast moves leave no gaps."""
    dx, dy = p2[0]-p1[0], p2[1]-p1[1]
    dist   = int((dx*dx + dy*dy) ** 0.5)
    n      = max(1, dist // gap)
    return [(int(p1[0]+dx*i/n), int(p1[1]+dy*i/n)) for i in range(1, n+1)]


# ─── Toolbar ──────────────────────────────────────────────────────────────────
def _toolbar_layout(frame_w):
    n      = len(PNAMES)
    usable = frame_w - 120          # leave 120px right for brush indicator
    slot   = usable // n
    pad    = (usable - slot * n) // (n + 1)
    centers = []
    for i in range(n):
        cx = pad + i * (slot + pad) + slot // 2
        centers.append(cx)
    return centers, slot

def build_toolbar(frame_w, h, selected, brush):
    bar = np.zeros((h, frame_w, 3), dtype=np.uint8)
    # subtle gradient bg
    for y in range(h):
        v = int(14 + y / h * 18)
        bar[y, :] = (v, v, v + 5)

    centers, slot = _toolbar_layout(frame_w)
    cy = h // 2

    for i, (name, bgr) in enumerate(zip(PNAMES, PCOLORS)):
        cx = centers[i]
        sel = (i == selected)

        # Glow behind selected
        if sel:
            for gr, ga in [(30, 0.08), (24, 0.18)]:
                ov = bar.copy()
                gc = bgr if name != "Eraser" else (160,160,160)
                cv2.circle(ov, (cx, cy), gr, gc, -1, cv2.LINE_AA)
                cv2.addWeighted(ov, ga, bar, 1-ga, 0, bar)
            cv2.circle(bar, (cx, cy), 23, (255,255,255), 2, cv2.LINE_AA)

        # Swatch
        sc = bgr if name != "Eraser" else (55, 55, 60)
        cv2.circle(bar, (cx, cy), 19, sc, -1, cv2.LINE_AA)
        cv2.circle(bar, (cx, cy), 19, (200,200,200), 1, cv2.LINE_AA)

        # Eraser X mark
        if name == "Eraser":
            cv2.line(bar,(cx-9,cy-9),(cx+9,cy+9),(190,190,190),2,cv2.LINE_AA)
            cv2.line(bar,(cx+9,cy-9),(cx-9,cy+9),(190,190,190),2,cv2.LINE_AA)

        # Label
        lbl = name[:3] if len(name) > 5 else name
        fs  = 0.37
        (tw,_),_ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_DUPLEX, fs, 1)
        cv2.putText(bar, lbl, (cx-tw//2, cy+36),
                    cv2.FONT_HERSHEY_DUPLEX, fs, (190,190,190), 1, cv2.LINE_AA)

    # Brush indicator
    bx = frame_w - 75
    cv2.putText(bar,"Brush",(bx-16,cy-14),cv2.FONT_HERSHEY_DUPLEX,
                0.34,(140,140,150),1,cv2.LINE_AA)
    r = max(3, min(20, brush//2))
    cv2.circle(bar,(bx+8,cy+6),r,(210,210,210),-1,cv2.LINE_AA)
    cv2.putText(bar,f"{brush}px",(bx-8,cy+34),cv2.FONT_HERSHEY_DUPLEX,
                0.34,(140,140,150),1,cv2.LINE_AA)

    # Bottom hint
    cv2.putText(bar,"[ ]=size  C=clear  S=save  Q=quit",
                (8,h-7),cv2.FONT_HERSHEY_DUPLEX,0.30,(80,80,90),1)
    return bar

def toolbar_hit(lm_x, frame_w):
    """Return color index if finger is over a swatch, else -1."""
    px = int(lm_x * frame_w)
    centers, slot = _toolbar_layout(frame_w)
    for i, cx in enumerate(centers):
        if abs(px - cx) <= slot // 2 + 4:
            return i
    return -1


# ─── Stroke drawing (thick + filled + gap-free) ───────────────────────────────
def paint(canvas, p1, p2, color, thick, erase):
    c = (0, 0, 0) if erase else color
    r = thick // 2
    for pt in interp_pts(p1, p2, gap=2):
        cv2.circle(canvas, pt, r, c, -1, cv2.LINE_AA)
    cv2.line(canvas, p1, p2, c, thick, cv2.LINE_AA)


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    mp_hands = mp.solutions.hands
    hands    = mp_hands.Hands(
        static_image_mode        = False,
        max_num_hands            = 1,
        model_complexity         = 1,    # accurate model
        min_detection_confidence = 0.75,
        min_tracking_confidence  = 0.75,
    )

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    cap.set(cv2.CAP_PROP_FPS, 30)

    ret, test = cap.read()
    if not ret:
        print("❌  Camera not found.")
        return

    fh, fw   = test.shape[:2]
    canvas   = np.zeros((fh, fw, 3), dtype=np.uint8)
    kal      = Kalman2D()

    sel      = 0
    brush    = BRUSH_INIT
    prev_pt  = None
    save_n   = 0

    # Window — medium, centered
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, WIN_W, WIN_H)
    cv2.moveWindow(WIN_NAME, max(0,(1366-WIN_W)//2), max(0,(768-WIN_H)//2))

    print("✋  AIR PAINTER ready!   [ / ] = brush   S = save   C = clear   Q = quit")

    while True:
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        # Hand tracking
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = hands.process(rgb)
        rgb.flags.writeable = True

        fpt       = None
        cur_mode  = "none"
        in_tb     = False

        if res.multi_hand_landmarks:
            lm       = res.multi_hand_landmarks[0].landmark
            cur_mode = mode(lm)

            # Kalman-smoothed fingertip
            rx, ry = lm[8].x * fw, lm[8].y * fh
            sx, sy = kal.update(rx, ry)
            fpt    = (sx, sy)
            in_tb  = sy < TOOLBAR_H

            if in_tb and cur_mode in ("draw", "hover"):
                hit = toolbar_hit(lm[8].x, fw)
                if hit >= 0:
                    sel = hit
                prev_pt = None

            elif cur_mode == "draw" and not in_tb:
                erase = (PNAMES[sel] == "Eraser")
                thick = ERASER_SZ if erase else brush
                if prev_pt is not None:
                    paint(canvas, prev_pt, fpt, PCOLORS[sel], thick, erase)
                prev_pt = fpt
            else:
                prev_pt = None
        else:
            kal.reset()
            prev_pt = None

        # ── Compose display ───────────────────────────────────────────────────
        display = (frame * 0.58).astype(np.uint8)

        # Paste strokes
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, m = cv2.threshold(gray, 4, 255, cv2.THRESH_BINARY)
        m3   = cv2.merge([m, m, m])
        display = np.where(m3 > 0, canvas, display)

        # Toolbar
        tb = build_toolbar(fw, TOOLBAR_H, sel, brush)
        display[:TOOLBAR_H] = cv2.addWeighted(display[:TOOLBAR_H], 0.22, tb, 0.94, 0)
        cv2.line(display, (0, TOOLBAR_H), (fw, TOOLBAR_H), (55,55,65), 1)

        # Cursor
        if fpt:
            erase  = (PNAMES[sel] == "Eraser")
            ccol   = PCOLORS[sel]
            cr     = (ERASER_SZ if erase else brush) // 2

            if erase:
                cv2.circle(display, fpt, cr+2, (255,255,255), 1, cv2.LINE_AA)
                cv2.circle(display, fpt, cr,   (120,120,120), 1, cv2.LINE_AA)
            elif in_tb or cur_mode == "hover":
                cv2.circle(display, fpt, 14, (255,255,255), 2, cv2.LINE_AA)
                cv2.circle(display, fpt, 10, ccol, 1, cv2.LINE_AA)
            else:
                cv2.circle(display, fpt, cr+3, (255,255,255), 2, cv2.LINE_AA)
                cv2.circle(display, fpt, cr,   ccol, -1, cv2.LINE_AA)

            lbl = ("SELECT" if in_tb
                   else "HOVER" if cur_mode=="hover"
                   else "DRAW"  if cur_mode=="draw"
                   else "")
            if lbl:
                cv2.putText(display, lbl, (fpt[0]+cr+5, fpt[1]-5),
                            cv2.FONT_HERSHEY_DUPLEX, 0.44, (255,255,255), 1, cv2.LINE_AA)

        # FPS
        ms = (time.perf_counter()-t0)*1000
        cv2.putText(display, f"{ms:.0f}ms", (fw-62, fh-9),
                    cv2.FONT_HERSHEY_DUPLEX, 0.35, (70,200,70), 1, cv2.LINE_AA)

        cv2.imshow(WIN_NAME, display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord('c'):
            canvas[:] = 0
            print("🗑  Canvas cleared.")
        elif key == ord('s'):
            bg   = np.full_like(canvas, 255)
            g    = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
            _, m2= cv2.threshold(g, 4, 255, cv2.THRESH_BINARY)
            m3   = cv2.merge([m2,m2,m2])
            out  = np.where(m3>0, canvas, bg)
            fn   = f"air_painting_{save_n:03d}.png"
            cv2.imwrite(fn, out)
            save_n += 1
            print(f"💾  Saved → {os.path.abspath(fn)}")
        elif key == ord('['):
            brush = max(BRUSH_MIN, brush - 3)
            print(f"🖌  Brush: {brush}px")
        elif key == ord(']'):
            brush = min(BRUSH_MAX, brush + 3)
            print(f"🖌  Brush: {brush}px")

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("👋  Closed.")

if __name__ == "__main__":
    main()
