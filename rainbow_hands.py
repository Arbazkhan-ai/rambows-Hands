"""
Rainbow Hands — Real-time hand tracking with:
  • Rainbow skeleton on each hand
  • Rainbow arcs + electric bolts between matching fingertips (when palms face)
  • Particle / sparkle / electric-current effects

Controls:  Q = quit   D = toggle debug
"""

import cv2
import numpy as np
import random
import math
import os

import mediapipe as mp
from mediapipe.tasks        import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe              import Image as MpImage, ImageFormat

# ─────────────────────────────────────────────────────────
#  Hand connections (same indices as the old solutions API)
# ─────────────────────────────────────────────────────────
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
]
FINGER_TIPS   = [4, 8, 12, 16, 20]      # thumb→pinky
FINGER_OFFSETS= [0.0, 0.2, 0.4, 0.6, 0.8]

MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")

# ─────────────────────────────────────────────────────────
#  Color helpers
# ─────────────────────────────────────────────────────────
def hsv2bgr(h: float, s: float = 1.0, v: float = 1.0):
    h6 = (h % 1.0) * 6.0
    i  = int(h6)
    f  = h6 - i
    p,q,t = v*(1-s), v*(1-s*f), v*(1-s*(1-f))
    r,g,b = [(v,t,p),(q,v,p),(p,v,t),(p,q,v),(t,p,v),(v,p,q)][i]
    return (int(b*255), int(g*255), int(r*255))

def rainbow(t: float, off: float = 0.0):
    return hsv2bgr((t + off) % 1.0)

# ─────────────────────────────────────────────────────────
#  Drawing helpers
# ─────────────────────────────────────────────────────────
def glow_add(dst, layer, radius: int, alpha: float):
    r = radius | 1
    cv2.addWeighted(dst, 1.0, cv2.GaussianBlur(layer, (r,r), 0), alpha, 0, dst)


def draw_rainbow_line(dst, p1, p2, time_off=0.0, thick=4, segs=24):
    """Segmented rainbow gradient line with soft glow."""
    x1,y1 = p1;  x2,y2 = p2
    glow = np.zeros_like(dst)
    pts  = [(int(x1+(x2-x1)*i/segs), int(y1+(y2-y1)*i/segs)) for i in range(segs+1)]
    for i in range(segs):
        c = rainbow(i/segs, time_off)
        cv2.line(glow, pts[i], pts[i+1], c, thick+4)
        cv2.line(dst,  pts[i], pts[i+1], c, thick)
        cv2.line(dst,  pts[i], pts[i+1], (255,255,255), max(1, thick//3))
    glow_add(dst, glow, 11, 0.8)


def draw_electric_arc(dst, p1, p2, color, jag=18, segs=14):
    """Jagged lightning-bolt arc."""
    x1,y1 = p1;  x2,y2 = p2
    dx,dy = x2-x1, y2-y1
    L     = math.hypot(dx,dy) or 1.0
    nx,ny = -dy/L, dx/L
    pts   = [(x1,y1)]
    for i in range(1, segs):
        t  = i/segs
        ox = random.uniform(-jag, jag)
        pts.append((int(x1+dx*t+nx*ox), int(y1+dy*t+ny*ox)))
    pts.append((x2,y2))
    glow = np.zeros_like(dst)
    for i in range(len(pts)-1):
        cv2.line(glow, pts[i], pts[i+1], color, 5)
        cv2.line(dst,  pts[i], pts[i+1], color, 2)
        cv2.line(dst,  pts[i], pts[i+1], (255,255,255), 1)
    glow_add(dst, glow, 7, 0.85)


def draw_rainbow_skeleton(dst, lms, h, w, t_off):
    n = len(HAND_CONNECTIONS)
    glow = np.zeros_like(dst)
    for idx, (a,b) in enumerate(HAND_CONNECTIONS):
        c  = rainbow(idx/n, t_off)
        ax = int(lms[a].x*w);  ay = int(lms[a].y*h)
        bx = int(lms[b].x*w);  by = int(lms[b].y*h)
        cv2.line(glow, (ax,ay), (bx,by), c, 6)
        cv2.line(dst,  (ax,ay), (bx,by), c,  2)
        cv2.line(dst,  (ax,ay), (bx,by), (255,255,255), 1)
    glow_add(dst, glow, 7, 0.8)


def draw_rainbow_landmarks(dst, lms, h, w, t_off):
    glow = np.zeros_like(dst)
    for i, lm in enumerate(lms):
        c  = rainbow(i/21, t_off)
        cx = int(lm.x*w);  cy = int(lm.y*h)
        cv2.circle(glow, (cx,cy), 8, c, -1)
        cv2.circle(dst,  (cx,cy), 5, c, -1)
        cv2.circle(dst,  (cx,cy), 2, (255,255,255), -1)
    glow_add(dst, glow, 9, 0.75)


# ─────────────────────────────────────────────────────────
#  Particle system
# ─────────────────────────────────────────────────────────
class Particle:
    __slots__ = ('x','y','vx','vy','color','life','size','grav')
    def __init__(self, x, y, color):
        self.x,self.y = float(x), float(y)
        self.color = color
        spd = random.uniform(0.5, 2.5)
        ang = random.uniform(0, 2*math.pi)
        self.vx   = math.cos(ang)*spd
        self.vy   = math.sin(ang)*spd
        self.life = random.uniform(0.4, 0.75)
        self.size = random.uniform(0.8, 2.0)
        self.grav = random.uniform(0.02, 0.08)

    def update(self):
        self.x  += self.vx
        self.y  += self.vy
        self.vy += self.grav
        self.vx *= 0.97
        self.life -= 0.032
        self.size *= 0.96

    @property
    def alive(self): return self.life > 0 and self.size > 0.4

    def draw(self, layer):
        if not self.alive: return
        px,py = int(self.x), int(self.y)
        hh,ww = layer.shape[:2]
        if not (0<=px<ww and 0<=py<hh): return
        col = tuple(min(255, int(c*min(self.life*1.5, 1.0))) for c in self.color)
        r   = max(1, int(self.size))
        cv2.circle(layer, (px,py), r+1, col, -1)
        if r > 1:
            cv2.circle(layer, (px,py), max(1,r-1), (255,255,255), -1)


class ParticleSystem:
    MAX = 1800
    def __init__(self): self.pool = []

    def _spawn(self, x, y, color, n):
        avail = self.MAX - len(self.pool)
        for _ in range(min(n, avail)):
            self.pool.append(Particle(x, y, color))

    def sparks_at(self, x, y, color, n=6):      self._spawn(x,y,color,n)

    def sparks_along(self, p1, p2, t_off, n=8):
        for _ in range(n):
            t  = random.random()
            x  = int(p1[0]+(p2[0]-p1[0])*t)
            y  = int(p1[1]+(p2[1]-p1[1])*t)
            self._spawn(x, y, rainbow(t, t_off), 1)

    def update_draw(self, dst):
        alive = []
        layer = np.zeros_like(dst)
        for p in self.pool:
            p.update()
            if p.alive:
                p.draw(layer)
                alive.append(p)
        self.pool = alive
        glow_add(dst, layer, 7, 0.6)
        cv2.addWeighted(dst, 1.0, layer, 0.85, 0, dst)


# ─────────────────────────────────────────────────────────
#  Palm-facing detection (2-D cross product z-component)
# ─────────────────────────────────────────────────────────
def palm_normal_z(lms, w, h):
    def pt(i): return np.array([lms[i].x*w, lms[i].y*h])
    v1 = pt(5)  - pt(0)
    v2 = pt(17) - pt(0)
    return float(v1[0]*v2[1] - v1[1]*v2[0])

def hands_facing(lms1, lms2, w, h):
    return (palm_normal_z(lms1,w,h) * palm_normal_z(lms2,w,h)) < -500.0


# ─────────────────────────────────────────────────────────
#  Animated rainbow title
# ─────────────────────────────────────────────────────────
def draw_title(dst, text, x, y, t_off, scale=1.1):
    cx = x
    for i, ch in enumerate(text):
        c = rainbow(i/max(len(text),1), t_off)
        (tw,_),_ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_DUPLEX, scale, 2)
        cv2.putText(dst, ch, (cx,y), cv2.FONT_HERSHEY_DUPLEX, scale, c, 2, cv2.LINE_AA)
        cx += tw + 1


# ─────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────
def main():
    # Build MediaPipe HandLandmarker (Tasks API)
    base_opts = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    opts = mp_vision.HandLandmarkerOptions(
        base_options       = base_opts,
        running_mode       = mp_vision.RunningMode.VIDEO,
        num_hands          = 2,
        min_hand_detection_confidence = 0.6,
        min_hand_presence_confidence  = 0.6,
        min_tracking_confidence       = 0.6,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(opts)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    particles = ParticleSystem()
    t         = 0.0
    debug     = False
    frame_idx = 0

    print("Rainbow Hands running — press Q to quit, D for debug overlay")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame     = cv2.flip(frame, 1)
        h, w      = frame.shape[:2]
        t        += 0.025
        frame_idx += 1

        # Dark neon background
        frame = (frame * 0.55).astype(np.uint8)

        # ── MediaPipe inference ──────────────────────────
        mp_img  = MpImage(image_format=ImageFormat.SRGB,
                          data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ts_ms   = int(frame_idx * 1000 / 30)
        result  = landmarker.detect_for_video(mp_img, ts_ms)

        all_lms = result.hand_landmarks   # list[list[NormalizedLandmark]]

        for lms in all_lms:
            draw_rainbow_skeleton(frame, lms, h, w, t)
            draw_rainbow_landmarks(frame, lms, h, w, t)

        # ── Two-hand connection logic ────────────────────
        facing = False
        if len(all_lms) == 2:
            lms1, lms2 = all_lms[0], all_lms[1]
            facing = hands_facing(lms1, lms2, w, h)

            if facing:
                for fi, (tip_i, hue_off) in enumerate(zip(FINGER_TIPS, FINGER_OFFSETS)):
                    p1 = (int(lms1[tip_i].x*w), int(lms1[tip_i].y*h))
                    p2 = (int(lms2[tip_i].x*w), int(lms2[tip_i].y*h))

                    draw_rainbow_line(frame, p1, p2, time_off=t+hue_off)

                    for _ in range(2):
                        arc_col = rainbow(hue_off + t*0.7)
                        draw_electric_arc(frame, p1, p2, arc_col,
                                          jag=int(12 + 8*math.sin(t*3+fi)))

                    # Only tiny sparks at the two fingertips, every other frame
                    if frame_idx % 2 == 0:
                        particles.sparks_at(*p1, rainbow(hue_off+t),     n=1)
                        particles.sparks_at(*p2, rainbow(hue_off+t+0.5), n=1)

            if debug:
                n1 = palm_normal_z(lms1, w, h)
                n2 = palm_normal_z(lms2, w, h)
                cv2.putText(frame, f"N1={n1:.0f}  N2={n2:.0f}  facing={facing}",
                            (20, h-20), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (200,200,200), 1)

        # ── Particles ───────────────────────────────────
        particles.update_draw(frame)

        # ── HUD ─────────────────────────────────────────
        draw_title(frame, "RAINBOW HANDS", 20, 45, t)

        n_det = len(all_lms)
        if n_det == 2 and facing:
            msg_col = rainbow(t*0.5)
            cv2.putText(frame, "⚡ CONNECTED! ⚡", (20,82),
                        cv2.FONT_HERSHEY_DUPLEX, 0.8, msg_col, 2, cv2.LINE_AA)
        elif n_det == 2:
            cv2.putText(frame, "Face palms toward each other", (20,82),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180,180,180), 1)
        else:
            cv2.putText(frame, f"Show both hands  ({n_det}/2 detected)", (20,82),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (140,140,140), 1)

        cv2.putText(frame, "Q=Quit  D=Debug", (w-195, h-12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100,100,100), 1)

        cv2.imshow("Rainbow Hands", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('d'):
            debug = not debug

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
