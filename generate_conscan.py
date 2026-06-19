#!/usr/bin/env python3
"""
Conical Scan (con-scan) tracking in a Gen-2 infrared missile seeker.
Renders a narrated, multi-scene explainer animation to MP4.

Physics model
-------------
The seeker's instantaneous field of view (IFOV) is squinted off the
boresight (tracking) axis by a small angle and spun, so it traces a
circle -> a cone of look directions. The IR detector output is modeled
as a Gaussian response in the angular distance between the IFOV centre
and the target:

        s(t) = exp( -d(t)^2 / (2 sigma^2) )

  * target ON the boresight axis  -> d(t) is constant  -> flat signal
    (no modulation = "the null") .
  * target OFF axis -> d(t) rises and falls once per scan revolution
    -> the signal is AMPLITUDE-MODULATED at the scan frequency.
        - depth of modulation  ~  magnitude of the angular error
        - phase of the peak     =  direction of the error
  Comparing this AM envelope against the scan's phase reference yields
  pitch & yaw error commands that drive the gimbal to re-centre the target.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Ellipse, Wedge
import imageio.v2 as imageio
import imageio_ffmpeg  # noqa: F401  (ensures bundled ffmpeg is discoverable)

os.environ.setdefault("IMAGEIO_FFMPEG_EXE", imageio_ffmpeg.get_ffmpeg_exe())

# ----------------------------------------------------------------------
# Palette (oscilloscope / instrument-panel look)
# ----------------------------------------------------------------------
BG      = "#070b10"
PANEL   = "#0d141d"
EDGE    = "#1f3142"
GRID    = "#16ca8c"     # dim teal grid
GRIDDIM = "#10394a"
INK     = "#cfe6f2"
DIM     = "#5e7d90"
SCANCOL = "#ffb000"     # IFOV / scan -> amber
TARGET  = "#ff3b6b"     # target hot-spot -> red/magenta
TRACE   = "#39ff5a"     # detector trace -> green
REF     = "#3aa0ff"     # scan phase reference -> blue
WARN    = "#ff6a00"
FLARE   = "#ffd23b"

FPS = 30
W, H = 1280, 720

# ----------------------------------------------------------------------
# Scene timeline  (label, seconds)
# ----------------------------------------------------------------------
SCENES = [
    ("title",    3.5),
    ("optics",   6.0),
    ("cone",     5.0),
    ("onaxis",   6.0),
    ("offaxis",  7.5),
    ("loop",     7.5),
    ("flares",   6.5),
    ("recap",    4.5),
]
scene_frames = [(name, int(round(sec * FPS))) for name, sec in SCENES]
TOTAL = sum(n for _, n in scene_frames)

# Map global frame -> (scene_name, local_frame, local_total, scene_t in 0..1)
_frame_index = []
for name, n in scene_frames:
    for i in range(n):
        _frame_index.append((name, i, n, i / max(1, n - 1)))


def ease(t):
    """smoothstep easing 0..1"""
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


# Scan parameters (in the FOV panel's coordinate frame)
R_SCAN = 0.70          # squint radius the IFOV traces
SIGMA  = 0.52          # detector angular response width
SCAN_HZ_VIS = 0.9      # visual scan revolutions per second (slowed for clarity)

# Rolling detector-signal history (filled as global frames advance)
sig_hist = []          # list of (phase_angle, signal)
HIST_LEN = 150


def detector_signal(ifov_xy, target_xy):
    d2 = (ifov_xy[0] - target_xy[0]) ** 2 + (ifov_xy[1] - target_xy[1]) ** 2
    return np.exp(-d2 / (2 * SIGMA ** 2))


# ----------------------------------------------------------------------
# Figure / axes scaffold
# ----------------------------------------------------------------------
fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
fig.patch.set_facecolor(BG)

# Title bar
ax_title = fig.add_axes([0.0, 0.905, 1.0, 0.095]); ax_title.axis("off")
# Big FOV panel (left)
ax_fov   = fig.add_axes([0.045, 0.205, 0.46, 0.64])
# Side-view cone geometry (top right)
ax_cone  = fig.add_axes([0.55, 0.50, 0.42, 0.345])
# Detector signal (bottom right)
ax_sig   = fig.add_axes([0.55, 0.205, 0.42, 0.235])
# Caption strip
ax_cap   = fig.add_axes([0.0, 0.0, 1.0, 0.185]); ax_cap.axis("off")


def style_panel(ax, title):
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_color(EDGE); s.set_linewidth(1.4)
    ax.tick_params(colors=DIM, labelsize=7, length=0)
    if title:
        ax.set_title(title, color=DIM, fontsize=9.5, fontfamily="monospace",
                     loc="left", pad=6)


def draw_title_bar(scene):
    ax_title.cla(); ax_title.axis("off")
    ax_title.set_xlim(0, 1); ax_title.set_ylim(0, 1)
    ax_title.add_patch(plt.Rectangle((0, 0), 1, 1, color="#0a1118"))
    ax_title.add_patch(plt.Rectangle((0, 0), 1, 0.06, color=SCANCOL, alpha=0.85))
    ax_title.text(0.012, 0.55, "CONICAL  SCAN", color=INK, fontsize=20,
                  fontweight="bold", fontfamily="monospace", va="center")
    ax_title.text(0.30, 0.55, "Gen-2 Infrared Missile Seeker  ·  target tracking",
                  color=DIM, fontsize=11, fontfamily="monospace", va="center")
    # progress dots for scenes
    names = [s[0] for s in SCENES]
    idx = names.index(scene)
    for k in range(len(names)):
        x = 0.965 - (len(names) - 1 - k) * 0.018
        ax_title.add_patch(Circle((x, 0.55), 0.006,
                                   color=SCANCOL if k <= idx else DIM,
                                   transform=ax_title.transAxes))


def caption(lines, accent=SCANCOL):
    ax_cap.cla(); ax_cap.axis("off")
    ax_cap.set_xlim(0, 1); ax_cap.set_ylim(0, 1)
    ax_cap.add_patch(plt.Rectangle((0, 0), 1, 1, color="#0a1118"))
    ax_cap.add_patch(plt.Rectangle((0.0, 0.0), 0.006, 1, color=accent))
    y = 0.74
    for i, ln in enumerate(lines):
        ax_cap.text(0.02, y, ln,
                    color=INK if i == 0 else DIM,
                    fontsize=13 if i == 0 else 11.5,
                    fontfamily="monospace", va="center")
        y -= 0.30


# ----------------------------------------------------------------------
# Reusable drawing blocks
# ----------------------------------------------------------------------
def draw_fov(ax, target_xy, ifov_xy, scan_phase, show_scan=True,
             show_error=False, glow=True, label_null=False):
    """The focal-plane / field-of-view display."""
    ax.cla(); style_panel(ax, "SEEKER  FIELD  OF  VIEW   (looking down the axis)")
    ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.4, 1.4); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])

    # range rings
    for r in (0.35, 0.7, 1.05):
        ax.add_patch(Circle((0, 0), r, fill=False, ec=GRIDDIM, lw=1.0))
    ax.axhline(0, color=GRIDDIM, lw=0.8)
    ax.axvline(0, color=GRIDDIM, lw=0.8)

    # boresight / tracking axis crosshair
    ax.plot(0, 0, marker="+", ms=16, mew=2.0, color=GRID)
    ax.text(0.04, -0.16, "boresight\n(tracking axis)", color=GRID,
            fontsize=7.5, fontfamily="monospace", va="top")

    if show_scan:
        # the circular scan path traced by the IFOV  (the cone, seen end-on)
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(R_SCAN * np.cos(th), R_SCAN * np.sin(th),
                color=SCANCOL, lw=1.1, ls=(0, (4, 3)), alpha=0.7)
        # current IFOV spot with glow
        if glow:
            for gr, ga in ((0.30, 0.10), (0.22, 0.16), (0.15, 0.28)):
                ax.add_patch(Circle(ifov_xy, gr, color=SCANCOL, alpha=ga, lw=0))
        ax.add_patch(Circle(ifov_xy, 0.085, fc=SCANCOL, ec="white", lw=1.0))
        # radial spoke from axis to IFOV -> shows scan phase
        ax.plot([0, ifov_xy[0]], [0, ifov_xy[1]], color=SCANCOL, lw=1.0, alpha=0.5)
        ax.text(ifov_xy[0], ifov_xy[1] + 0.16, "IFOV", color=SCANCOL,
                fontsize=8, fontfamily="monospace", ha="center")

    # target hot-spot (a jet's exhaust plume)
    tx, ty = target_xy
    for gr, ga in ((0.16, 0.18), (0.10, 0.32)):
        ax.add_patch(Circle((tx, ty), gr, color=TARGET, alpha=ga, lw=0))
    ax.add_patch(Circle((tx, ty), 0.05, fc=TARGET, ec="white", lw=1.0))
    ax.text(tx, ty - 0.17, "target IR\nsource", color=TARGET, fontsize=7.5,
            fontfamily="monospace", ha="center", va="top")

    if show_error and (abs(tx) > 1e-3 or abs(ty) > 1e-3):
        ax.add_patch(FancyArrowPatch((0, 0), (tx, ty),
                     arrowstyle="-|>", mutation_scale=14,
                     color=WARN, lw=2.0))
        ax.text(tx / 2 - 0.05, ty / 2 + 0.10, "error", color=WARN,
                fontsize=8.5, fontfamily="monospace")

    if label_null:
        ax.text(0, 1.22, "ON AXIS  →  NO MODULATION  (null)", color=TRACE,
                fontsize=9.5, fontfamily="monospace", ha="center",
                fontweight="bold")


def draw_cone(ax, scan_phase, squint=0.32, active=True):
    """Side view: the line of sight sweeping out a cone."""
    ax.cla(); style_panel(ax, "SCAN  GEOMETRY   (side view)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("auto")
    ax.set_xticks([]); ax.set_yticks([])

    apex = (0.12, 0.5)          # seeker / detector vertex
    base_x = 0.86               # cone base (the scene being looked at)
    cy = 0.5

    # missile nose
    nose = Polygon([(0.0, 0.40), (0.0, 0.60), (0.12, 0.52), (0.12, 0.48)],
                   closed=True, fc="#243748", ec=DIM, lw=1.2)
    ax.add_patch(nose)
    ax.add_patch(Wedge(apex, 0.045, -90, 90, fc=SCANCOL, ec="white",
                       lw=0.8, alpha=0.9))  # IR dome
    ax.text(0.06, 0.30, "seeker", color=DIM, fontsize=7.5,
            fontfamily="monospace", ha="center")

    # boresight axis
    ax.plot([apex[0], base_x + 0.02], [cy, cy], color=GRID, lw=1.0,
            ls=(0, (5, 4)), alpha=0.8)
    ax.text(base_x - 0.02, cy + 0.05, "boresight axis", color=GRID,
            fontsize=7.5, fontfamily="monospace", ha="right")

    # the cone of look directions
    base_ry = 0.30 * squint / 0.32 + 0.0
    base_ry = 0.30
    base_rx = 0.055
    ax.add_patch(Ellipse((base_x, cy), 2 * base_rx, 2 * base_ry,
                         fill=False, ec=SCANCOL, lw=1.2, ls=(0, (4, 3)),
                         alpha=0.65))
    for sgn in (1, -1):
        ax.plot([apex[0], base_x], [cy, cy + sgn * base_ry],
                color=SCANCOL, lw=1.0, alpha=0.35)

    if active:
        # current line of sight to a point on the base ellipse
        ang = scan_phase
        bx = base_x + base_rx * np.cos(ang)
        by = cy + base_ry * np.sin(ang)
        ax.plot([apex[0], bx], [cy, by], color=SCANCOL, lw=2.2)
        for gr, ga in ((0.030, 0.25), (0.018, 0.5)):
            ax.add_patch(Circle((bx, by), gr, color=SCANCOL, alpha=ga, lw=0))
        ax.add_patch(Circle((bx, by), 0.013, fc="white", ec=SCANCOL, lw=1.0))
        ax.text(0.40, 0.80, "instantaneous\nline of sight", color=SCANCOL,
                fontsize=8, fontfamily="monospace", ha="center")
        ax.annotate("", xy=(0.30, cy - 0.02), xytext=(0.30, cy - 0.13),
                    arrowprops=dict(arrowstyle="<->", color=DIM, lw=1.0))
        ax.text(0.32, cy - 0.085, "squint\nangle", color=DIM, fontsize=7,
                fontfamily="monospace", va="center")


def draw_signal(ax, mod_label="", show_envelope=False, ref_marks=True):
    """Scrolling detector amplitude trace."""
    ax.cla(); style_panel(ax, "DETECTOR  SIGNAL   (amplitude vs time)")
    ax.set_xlim(0, HIST_LEN); ax.set_ylim(-0.05, 1.15)
    ax.set_yticks([0, 0.5, 1.0]); ax.set_yticklabels(["0", "", "max"])
    ax.set_xticks([])
    ax.grid(True, color=GRIDDIM, lw=0.6)

    if sig_hist:
        ph = np.array([p for p, _ in sig_hist])
        s  = np.array([v for _, v in sig_hist])
        x  = np.arange(len(s))
        # normalise display so flat signals sit mid-high, modulation visible
        ax.plot(x, s, color=TRACE, lw=1.8)
        ax.fill_between(x, 0, s, color=TRACE, alpha=0.12)
        # leading dot
        ax.add_patch(Circle((x[-1], s[-1]), 1.4, fc="white", ec=TRACE, lw=1.0))

        if show_envelope and len(s) > 6:
            ax.plot(x, s, color=TRACE, lw=0.0)
            # mark peaks/troughs of envelope
            mx = s.max(); mn = s.min()
            ax.axhline(mx, color="#9affb0", lw=0.8, ls=":")
            ax.axhline(mn, color="#9affb0", lw=0.8, ls=":")
            ax.annotate("", xy=(HIST_LEN * 0.07, mx), xytext=(HIST_LEN * 0.07, mn),
                        arrowprops=dict(arrowstyle="<->", color="#9affb0", lw=1.3))
            ax.text(HIST_LEN * 0.10, (mx + mn) / 2,
                    "modulation\ndepth ∝ error", color="#9affb0", fontsize=8,
                    fontfamily="monospace", va="center")

        if ref_marks:
            # scan phase reference: tick whenever phase crosses 0
            for i in range(1, len(ph)):
                if (ph[i - 1] % (2 * np.pi)) > (ph[i] % (2 * np.pi)):
                    ax.axvline(i, color=REF, lw=0.8, alpha=0.6)
            ax.text(2, 1.06, "│ scan phase reference", color=REF, fontsize=7.5,
                    fontfamily="monospace")

    if mod_label:
        ax.text(0.5, 0.5, mod_label, transform=ax.transAxes, color=DIM,
                fontsize=10, fontfamily="monospace", ha="center", va="center")


def push_signal(ifov_xy, target_xy, phase):
    sig_hist.append((phase, detector_signal(ifov_xy, target_xy)))
    if len(sig_hist) > HIST_LEN:
        del sig_hist[0]


def grab():
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    return buf.copy()


# ----------------------------------------------------------------------
# Scene renderers
# ----------------------------------------------------------------------
def hide(ax):
    ax.cla(); ax.set_facecolor(BG); ax.axis("off")


def render_title(t):
    draw_title_bar("title")
    for ax in (ax_fov, ax_cone, ax_sig):
        hide(ax)
    # central splash on ax_fov region using full lower area
    hide(ax_cap)
    big = fig.add_axes([0.0, 0.20, 1.0, 0.62]) if not hasattr(render_title, "ax") else render_title.ax
    render_title.ax = big
    big.cla(); big.axis("off"); big.set_xlim(0, 1); big.set_ylim(0, 1)
    big.set_facecolor(BG)
    a = ease(t * 1.6)
    # decorative orbiting IFOV around a centre
    cx, cy = 0.5, 0.56
    ang = 2 * np.pi * 1.2 * t
    for r in (0.20, 0.13):
        th = np.linspace(0, 2 * np.pi, 120)
        big.plot(cx + r * np.cos(th) * 1.7, cy + r * np.sin(th),
                 color=SCANCOL, lw=1.0, alpha=0.25 * a, ls=(0, (4, 3)))
    ix, iy = cx + 0.20 * np.cos(ang) * 1.7, cy + 0.20 * np.sin(ang)
    for gr, ga in ((0.05, 0.15), (0.03, 0.35)):
        big.add_patch(Circle((ix, iy), gr, color=SCANCOL, alpha=ga * a, lw=0,
                             transform=big.transData))
    big.plot(cx, cy, "+", ms=18, mew=2, color=GRID, alpha=a)
    big.text(0.5, 0.30, "How a conical-scan seeker", color=INK, fontsize=22,
             ha="center", fontfamily="monospace", alpha=a, fontweight="bold")
    big.text(0.5, 0.20, "keeps the target on its axis", color=SCANCOL,
             fontsize=18, ha="center", fontfamily="monospace", alpha=a)
    big.text(0.5, 0.08, "an educational walkthrough", color=DIM, fontsize=11,
             ha="center", fontfamily="monospace", alpha=a)


def clear_title_splash():
    if hasattr(render_title, "ax"):
        render_title.ax.remove()
        del render_title.ax


# Fixed target offset used in the off-axis scene
OFF_TGT = np.array([0.46, 0.30])


def main_render(name, t, gframe):
    draw_title_bar(name)
    phase = 2 * np.pi * SCAN_HZ_VIS * (gframe / FPS)
    ifov = np.array([R_SCAN * np.cos(phase), R_SCAN * np.sin(phase)])

    if name == "optics":
        # FOV with scan starting up; cone building; explain hardware
        target = np.array([0.0, 0.0])
        draw_fov(ax_fov, target, ifov, phase, show_scan=True, glow=True)
        draw_cone(ax_cone, phase, active=True)
        hide(ax_sig); ax_sig.set_facecolor(PANEL)
        style_panel(ax_sig, "DETECTOR  SIGNAL   (amplitude vs time)")
        ax_sig.text(0.5, 0.5, "detector warming up …", transform=ax_sig.transAxes,
                    color=DIM, fontsize=10, ha="center", va="center",
                    fontfamily="monospace")
        caption([
            "A tilted, spinning mirror squints the detector's narrow field of",
            "view off the boresight, then whirls it around — sweeping a CONE.",
        ])

    elif name == "cone":
        target = np.array([0.0, 0.0])
        draw_fov(ax_fov, target, ifov, phase, show_scan=True, glow=True)
        draw_cone(ax_cone, phase, active=True)
        push_signal(ifov, target, phase)
        draw_signal(ax_sig, ref_marks=True)
        caption([
            "End-on, that cone looks like the amber IFOV orbiting the axis.",
            "Each lap = one scan revolution; the blue ticks mark scan phase 0°.",
        ])

    elif name == "onaxis":
        target = np.array([0.0, 0.0])
        draw_fov(ax_fov, target, ifov, phase, show_scan=True, glow=True,
                 label_null=True)
        draw_cone(ax_cone, phase, active=True)
        push_signal(ifov, target, phase)
        draw_signal(ax_sig, ref_marks=True)
        caption([
            "TARGET ON AXIS: the IFOV stays the SAME distance from it all lap,",
            "so the detector output is FLAT. No modulation = perfectly centred.",
        ], accent=TRACE)

    elif name == "offaxis":
        target = OFF_TGT
        draw_fov(ax_fov, target, ifov, phase, show_scan=True, glow=True,
                 show_error=True)
        draw_cone(ax_cone, phase, active=True)
        push_signal(ifov, target, phase)
        draw_signal(ax_sig, show_envelope=True, ref_marks=True)
        # annotate where IFOV is closest to target
        caption([
            "TARGET OFF AXIS: the IFOV sweeps NEAR it, then FAR — so the signal",
            "is amplitude-modulated. Depth → how far off;  phase → which way.",
        ], accent=WARN)

    elif name == "loop":
        # target driven back to centre as the gimbal nulls the error
        k = ease(t)
        target = OFF_TGT * (1 - k)
        draw_fov(ax_fov, target, ifov, phase, show_scan=True, glow=True,
                 show_error=(k < 0.92))
        draw_cone(ax_cone, phase, active=True)
        push_signal(ifov, target, phase)
        draw_signal(ax_sig, show_envelope=(k < 0.6), ref_marks=True)
        caption([
            "CLOSING THE LOOP: electronics compare the AM envelope to the phase",
            "reference → pitch & yaw commands swing the gimbal → error → 0.",
        ], accent=REF)

    elif name == "flares":
        # show target on axis (null) and a flare drifting off-axis (modulates)
        target = np.array([0.0, 0.0])
        draw_fov(ax_fov, target, ifov, phase, show_scan=True, glow=True)
        # flare decoy drifting outward
        fk = ease(t)
        fpos = np.array([-0.2 - 0.7 * fk, -0.15 - 0.55 * fk])
        for gr, ga in ((0.14, 0.20), (0.08, 0.40)):
            ax_fov.add_patch(Circle(fpos, gr, color=FLARE, alpha=ga * (1 - 0.3 * fk), lw=0))
        ax_fov.add_patch(Circle(fpos, 0.045, fc=FLARE, ec="white", lw=1.0))
        ax_fov.text(fpos[0], fpos[1] - 0.16, "flare\ndecoy", color=FLARE,
                    fontsize=7.5, fontfamily="monospace", ha="center", va="top")
        draw_cone(ax_cone, phase, active=True)
        # signal: tracked target -> flat; (con-scan keeps null on the target)
        push_signal(ifov, target, phase)
        draw_signal(ax_sig, ref_marks=True)
        caption([
            "WHY GEN-2: con-scan holds the NULL on the tracked target. A flare that",
            "breaks away sits off-axis → it modulates → easier to spot & reject.",
        ], accent=FLARE)

    elif name == "recap":
        target = np.array([0.0, 0.0])
        draw_fov(ax_fov, target, ifov, phase, show_scan=True, glow=True)
        draw_cone(ax_cone, phase, active=True)
        push_signal(ifov, target, phase)
        draw_signal(ax_sig, ref_marks=True)
        caption([
            "RECAP:  spin a squinted IFOV in a cone → on-axis = flat (null),",
            "off-axis = AM.  Depth=error size, phase=error direction → re-centre.",
        ])


# ----------------------------------------------------------------------
# Render loop -> MP4
# ----------------------------------------------------------------------
OUT = "/home/user/harmeet/conical_scan_explained.mp4"
writer = imageio.get_writer(OUT, fps=FPS, codec="libx264", quality=8,
                            macro_block_size=8,
                            ffmpeg_params=["-pix_fmt", "yuv420p"])

print(f"Rendering {TOTAL} frames ({TOTAL/FPS:.1f}s) ...")
prev_scene = None
for gframe, (name, lf, ln, t) in enumerate(_frame_index):
    if name != prev_scene:
        if prev_scene == "title":
            clear_title_splash()
        # reset signal history at the boundary into the first signal scene
        if name in ("cone",):
            sig_hist.clear()
        prev_scene = name

    if name == "title":
        render_title(t)
    else:
        main_render(name, t, gframe)

    writer.append_data(grab())
    if gframe % 60 == 0:
        print(f"  frame {gframe}/{TOTAL}  scene={name}")

writer.close()
print("DONE ->", OUT)
