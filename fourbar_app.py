"""
Four-Bar Linkage Simulator
==========================
  a = crank (input link)
  b = coupler
  c = rocker/follower
  d = ground (fixed link)
"""

import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import FancyArrowPatch
import matplotlib.animation as animation

# ─────────────────────────────────────────────
#  KINEMATICS
# ─────────────────────────────────────────────

def vector_loop(a, b, c, d, th2_deg):
    """
    Freudenstein / half-angle method.
    Returns (theta3_open, theta3_cross, theta4_open, theta4_cross) in degrees.
    """
    K1 = d / a
    K2 = d / c
    K3 = (d**2 + a**2 - b**2 + c**2) / (2 * a * c)

    A = np.cos(np.radians(th2_deg)) - K1 - K2 * np.cos(np.radians(th2_deg)) + K3
    B = -2 * np.sin(np.radians(th2_deg))
    C = K1 - (K2 + 1) * np.cos(np.radians(th2_deg)) + K3

    disc = B**2 - 4 * A * C
    if disc < 0:
        return None, None, None, None

    th4_open  = 2 * np.degrees(np.arctan((-B - np.sqrt(disc)) / (2 * A)))
    th4_cross = 2 * np.degrees(np.arctan((-B + np.sqrt(disc)) / (2 * A)))

    def th3(th4):
        val = (-d * np.sin(np.radians(th2_deg)) + c * np.sin(np.radians(th4))) / b
        val = np.clip(val, -1, 1)
        return np.degrees(np.arcsin(val))

    return th3(th4_open), th3(th4_cross), th4_open, th4_cross


def joint_positions(a, b, c, d, th2, th3, th4):
    """Return O2, A, B, O4 given angles in degrees."""
    O2 = np.array([0.0, 0.0])
    O4 = np.array([d,   0.0])
    A  = O2 + a * np.array([np.cos(np.radians(th2)), np.sin(np.radians(th2))])
    B  = O4 + c * np.array([np.cos(np.radians(th4)), np.sin(np.radians(th4))])
    return O2, A, B, O4


def full_cycle(a, b, c, d, config="open"):
    """Compute joint positions for a full crank rotation."""
    angles = np.linspace(0, 360, 361)
    positions = []
    for th2 in angles:
        res = vector_loop(a, b, c, d, th2)
        th3o, th3x, th4o, th4x = res
        if config == "open":
            th3, th4 = th3o, th4o
        else:
            th3, th4 = th3x, th4x
        if th3 is None:
            positions.append(None)
            continue
        pts = joint_positions(a, b, c, d, th2, th3, th4)
        positions.append((th2, th3, th4, pts))
    return angles, positions


# ─────────────────────────────────────────────
#  COLOUR PALETTE
# ─────────────────────────────────────────────

DARK_BG    = "#0d1117"
PANEL_BG   = "#161b22"
BORDER     = "#30363d"
ACCENT     = "#58a6ff"
ACCENT2    = "#3fb950"
ACCENT3    = "#f78166"
ACCENT4    = "#d2a8ff"
TEXT_PRI   = "#e6edf3"
TEXT_SEC   = "#8b949e"
INPUT_BG   = "#21262d"

C_CRANK    = "#58a6ff"   # blue
C_COUPLER  = "#3fb950"   # green
C_ROCKER   = "#f78166"   # red-orange
C_GROUND   = "#8b949e"   # grey
C_TRACE    = "#d2a8ff"   # purple


# ─────────────────────────────────────────────
#  MAIN APPLICATION
# ─────────────────────────────────────────────

class FourBarApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Four-Bar Linkage Simulator")
        self.root.configure(bg=DARK_BG)
        self.root.geometry("1200x780")
        self.root.minsize(900, 600)

        self._anim = None
        self._anim_running = False
        self._frame_idx = 0
        self._cycle_data = None

        self._build_ui()
        self._plot_static()   # draw default on launch

    # ── UI CONSTRUCTION ──────────────────────────────

    def _build_ui(self):
        # ── left panel ──
        left = tk.Frame(self.root, bg=PANEL_BG, width=260)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(12, 0), pady=12)
        left.pack_propagate(False)

        self._title_label(left, "⚙  Four-Bar Simulator")
        self._section(left, "LINK LENGTHS")

        self.vars = {}
        defaults = {"a (crank)": 1.0, "b (coupler)": 2.2,
                    "c (rocker)": 2.3, "d (ground)":  2.5}
        for label, val in defaults.items():
            self._input_row(left, label, val)

        self._section(left, "INPUT ANGLE  θ₂")
        self.th2_var = tk.DoubleVar(value=60.0)
        self._slider_row(left, self.th2_var, 0, 360)

        self._section(left, "CONFIGURATION")
        self.config_var = tk.StringVar(value="open")
        rf = tk.Frame(left, bg=PANEL_BG)
        rf.pack(fill=tk.X, padx=12, pady=4)
        for txt, val in [("Open", "open"), ("Crossed", "cross")]:
            rb = tk.Radiobutton(rf, text=txt, variable=self.config_var, value=val,
                                bg=PANEL_BG, fg=TEXT_PRI, selectcolor=DARK_BG,
                                activebackground=PANEL_BG, activeforeground=ACCENT,
                                font=("Courier New", 10), command=self._plot_static)
            rb.pack(side=tk.LEFT, padx=6)

        self._section(left, "COUPLER TRACE")
        self.trace_var = tk.BooleanVar(value=True)
        cb = tk.Checkbutton(left, text="Show coupler point trace",
                            variable=self.trace_var,
                            bg=PANEL_BG, fg=TEXT_PRI, selectcolor=DARK_BG,
                            activebackground=PANEL_BG, activeforeground=ACCENT,
                            font=("Courier New", 10), command=self._plot_static)
        cb.pack(anchor="w", padx=14, pady=2)

        # buttons
        self._section(left, "ACTIONS")
        self._btn(left, "▶  PLOT",        self._plot_static,  ACCENT)
        self._btn(left, "⟳  ANIMATE",     self._toggle_anim,  ACCENT2)
        self._btn(left, "📊  FULL CYCLE",  self._plot_cycle,   ACCENT4)
        self._btn(left, "✕  STOP",         self._stop_anim,    ACCENT3)

        # info box
        self._section(left, "RESULTS")
        self.info_text = tk.Text(left, height=7, bg=INPUT_BG, fg=ACCENT2,
                                 font=("Courier New", 9), bd=0,
                                 insertbackground=TEXT_PRI, state=tk.DISABLED,
                                 relief=tk.FLAT)
        self.info_text.pack(fill=tk.X, padx=12, pady=4)

        # ── right canvas ──
        right = tk.Frame(self.root, bg=DARK_BG)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=12, pady=12)

        self.fig, self.ax = plt.subplots(figsize=(7, 6))
        self.fig.patch.set_facecolor(DARK_BG)
        self._style_ax(self.ax)

        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _title_label(self, parent, text):
        tk.Label(parent, text=text, bg=PANEL_BG, fg=ACCENT,
                 font=("Courier New", 13, "bold"),
                 pady=14).pack(fill=tk.X, padx=12)
        ttk.Separator(parent).pack(fill=tk.X, padx=12)

    def _section(self, parent, text):
        tk.Label(parent, text=text, bg=PANEL_BG, fg=TEXT_SEC,
                 font=("Courier New", 8, "bold"),
                 anchor="w", pady=6).pack(fill=tk.X, padx=14)

    def _input_row(self, parent, label, default):
        f = tk.Frame(parent, bg=PANEL_BG)
        f.pack(fill=tk.X, padx=12, pady=2)
        tk.Label(f, text=label, bg=PANEL_BG, fg=TEXT_PRI,
                 font=("Courier New", 10), width=14, anchor="w").pack(side=tk.LEFT)
        var = tk.DoubleVar(value=default)
        key = label.split()[0]          # "a", "b", "c", "d"
        self.vars[key] = var
        e = tk.Entry(f, textvariable=var, bg=INPUT_BG, fg=TEXT_PRI,
                     insertbackground=TEXT_PRI, relief=tk.FLAT,
                     font=("Courier New", 10), width=7,
                     highlightthickness=1, highlightbackground=BORDER,
                     highlightcolor=ACCENT)
        e.pack(side=tk.LEFT, padx=4)

    def _slider_row(self, parent, var, from_, to):
        f = tk.Frame(parent, bg=PANEL_BG)
        f.pack(fill=tk.X, padx=12, pady=2)
        s = tk.Scale(f, variable=var, from_=from_, to=to, orient=tk.HORIZONTAL,
                     bg=PANEL_BG, fg=TEXT_PRI, troughcolor=INPUT_BG,
                     highlightthickness=0, sliderlength=16,
                     font=("Courier New", 9), length=160,
                     command=lambda _: self._plot_static())
        s.pack(side=tk.LEFT)
        tk.Label(f, textvariable=var, bg=PANEL_BG, fg=ACCENT,
                 font=("Courier New", 10), width=5).pack(side=tk.LEFT)

    def _btn(self, parent, text, cmd, color):
        tk.Button(parent, text=text, command=cmd,
                  bg=INPUT_BG, fg=color, activebackground=BORDER,
                  activeforeground=color, relief=tk.FLAT,
                  font=("Courier New", 10, "bold"),
                  pady=6, cursor="hand2",
                  highlightthickness=1, highlightbackground=color
                  ).pack(fill=tk.X, padx=12, pady=3)

    # ── STYLING ──────────────────────────────────────

    def _style_ax(self, ax):
        ax.set_facecolor(DARK_BG)
        ax.tick_params(colors=TEXT_SEC, labelsize=8)
        ax.xaxis.label.set_color(TEXT_SEC)
        ax.yaxis.label.set_color(TEXT_SEC)
        ax.title.set_color(TEXT_PRI)
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER)
        ax.grid(True, color=BORDER, linewidth=0.5, linestyle="--", alpha=0.6)

    # ── HELPERS ──────────────────────────────────────

    def _get_params(self):
        try:
            a = float(self.vars["a"].get())
            b = float(self.vars["b"].get())
            c = float(self.vars["c"].get())
            d = float(self.vars["d"].get())
            th2 = float(self.th2_var.get())
            return a, b, c, d, th2
        except Exception:
            messagebox.showerror("Input Error", "Please enter valid numeric link lengths.")
            return None

    def _update_info(self, th2, th3, th4, O2, A, B, O4):
        self.info_text.config(state=tk.NORMAL)
        self.info_text.delete("1.0", tk.END)
        lines = [
            f"θ₂  = {th2:>8.2f}°",
            f"θ₃  = {th3:>8.2f}°",
            f"θ₄  = {th4:>8.2f}°",
            "─" * 22,
            f"O2  = ({O2[0]:.3f}, {O2[1]:.3f})",
            f"A   = ({A[0]:.3f},  {A[1]:.3f})",
            f"B   = ({B[0]:.3f},  {B[1]:.3f})",
            f"O4  = ({O4[0]:.3f},  {O4[1]:.3f})",
        ]
        self.info_text.insert(tk.END, "\n".join(lines))
        self.info_text.config(state=tk.DISABLED)

    # ── DRAWING ──────────────────────────────────────

    def _draw_linkage(self, ax, a, b, c, d, th2, th3, th4, alpha=1.0, trace=None):
        O2, A, B, O4 = joint_positions(a, b, c, d, th2, th3, th4)

        def link(p1, p2, color, lw=2.5, ls="-", label=None):
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]],
                    color=color, lw=lw, ls=ls, alpha=alpha,
                    solid_capstyle="round", label=label)

        link(O2, A,  C_CRANK,   lw=3,   label="Crank (a)")
        link(A,  B,  C_COUPLER, lw=3,   label="Coupler (b)")
        link(O4, B,  C_ROCKER,  lw=3,   label="Rocker (c)")
        link(O2, O4, C_GROUND,  lw=2.5, ls="--", label="Ground (d)")

        # joints
        for pt, col, mk, sz in [
            (O2, C_GROUND,  "o", 10),
            (A,  C_CRANK,   "s", 9),
            (B,  C_ROCKER,  "s", 9),
            (O4, C_GROUND,  "o", 10),
        ]:
            ax.plot(pt[0], pt[1], marker=mk, color=col, ms=sz,
                    mec="white", mew=1.2, alpha=alpha, zorder=5)

        # labels
        offset = 0.08
        for pt, name in [(O2, "O₂"), (A, "A"), (B, "B"), (O4, "O₄")]:
            ax.text(pt[0]+offset, pt[1]+offset, name,
                    color=TEXT_PRI, fontsize=8, alpha=alpha,
                    fontfamily="monospace")

        # angle arcs
        self._draw_arc(ax, O2, np.radians(th2), 0.25, C_CRANK,   "θ₂")
        self._draw_arc(ax, O4, np.radians(th4), 0.25, C_ROCKER,  "θ₄")

        # coupler trace
        if trace is not None:
            tx, ty = zip(*trace)
            ax.plot(tx, ty, color=C_TRACE, lw=1, alpha=0.5, zorder=2)

        return O2, A, B, O4

    def _draw_arc(self, ax, origin, angle, r, color, label):
        t = np.linspace(0, angle, 40)
        x = origin[0] + r * np.cos(t)
        y = origin[1] + r * np.sin(t)
        ax.plot(x, y, color=color, lw=1, alpha=0.7)
        mid = angle / 2
        ax.text(origin[0] + 1.4*r*np.cos(mid),
                origin[1] + 1.4*r*np.sin(mid),
                label, color=color, fontsize=8, fontfamily="monospace")

    # ── ACTIONS ──────────────────────────────────────

    def _plot_static(self, *_):
        self._stop_anim()
        p = self._get_params()
        if p is None:
            return
        a, b, c, d, th2 = p
        cfg = self.config_var.get()
        th3o, th3x, th4o, th4x = vector_loop(a, b, c, d, th2)

        if th3o is None:
            messagebox.showwarning("No Solution", "No valid configuration at this angle.")
            return

        th3 = th3o if cfg == "open" else th3x
        th4 = th4o if cfg == "open" else th4x

        # coupler trace
        trace = None
        if self.trace_var.get():
            trace = self._compute_trace(a, b, c, d, cfg)

        self.ax.cla()
        self._style_ax(self.ax)
        O2, A, B, O4 = self._draw_linkage(self.ax, a, b, c, d, th2, th3, th4, trace=trace)
        self._update_info(th2, th3, th4, O2, A, B, O4)

        self.ax.set_title(f"Four-Bar Linkage  |  θ₂ = {th2:.1f}°  [{cfg}]",
                          color=TEXT_PRI, fontsize=11, fontfamily="monospace")
        self.ax.set_xlabel("X", fontfamily="monospace")
        self.ax.set_ylabel("Y", fontfamily="monospace")
        handles = [
            mpatches.Patch(color=C_CRANK,   label=f"Crank a={a}"),
            mpatches.Patch(color=C_COUPLER, label=f"Coupler b={b}"),
            mpatches.Patch(color=C_ROCKER,  label=f"Rocker c={c}"),
            mpatches.Patch(color=C_GROUND,  label=f"Ground d={d}"),
        ]
        if self.trace_var.get():
            handles.append(mpatches.Patch(color=C_TRACE, label="Coupler trace"))
        self.ax.legend(handles=handles, loc="upper right",
                       facecolor=PANEL_BG, edgecolor=BORDER,
                       labelcolor=TEXT_PRI, fontsize=8)
        self.ax.set_aspect("equal")
        self.canvas.draw()

    def _compute_trace(self, a, b, c, d, cfg):
        """Midpoint of coupler for full 360°."""
        pts = []
        for th2 in np.linspace(0, 360, 360):
            res = vector_loop(a, b, c, d, th2)
            th3o, th3x, th4o, th4x = res
            th3 = th3o if cfg == "open" else th3x
            th4 = th4o if cfg == "open" else th4x
            if th3 is None:
                continue
            _, A, B, _ = joint_positions(a, b, c, d, th2, th3, th4)
            mid = (A + B) / 2
            pts.append(mid)
        return pts if pts else None

    def _toggle_anim(self):
        if self._anim_running:
            self._stop_anim()
        else:
            self._start_anim()

    def _start_anim(self):
        p = self._get_params()
        if p is None:
            return
        a, b, c, d, _ = p
        cfg = self.config_var.get()
        angles, positions = full_cycle(a, b, c, d, cfg)
        valid = [(th2, th3, th4, pts) for item in positions
                 if item is not None
                 for th2, th3, th4, pts in [item]]
        if not valid:
            messagebox.showwarning("No Solution", "No valid positions found.")
            return

        trace = self._compute_trace(a, b, c, d, cfg)
        self._anim_running = True
        self._frame_idx = 0

        def update(frame):
            if frame >= len(valid):
                return
            th2, th3, th4, _ = valid[frame]
            self.ax.cla()
            self._style_ax(self.ax)
            self._draw_linkage(self.ax, a, b, c, d, th2, th3, th4, trace=trace)
            O2, A, B, O4 = joint_positions(a, b, c, d, th2, th3, th4)
            self._update_info(th2, th3, th4, O2, A, B, O4)
            self.ax.set_title(f"Animating  |  θ₂ = {th2:.1f}°  [{cfg}]",
                              color=TEXT_PRI, fontsize=11, fontfamily="monospace")
            self.ax.set_aspect("equal")

        self._anim = animation.FuncAnimation(
            self.fig, update, frames=len(valid),
            interval=30, repeat=True, blit=False)
        self.canvas.draw()

    def _stop_anim(self):
        if self._anim is not None:
            self._anim.event_source.stop()
            self._anim = None
        self._anim_running = False

    def _plot_cycle(self):
        """Open a separate window with θ3 and θ4 over full crank rotation."""
        p = self._get_params()
        if p is None:
            return
        a, b, c, d, _ = p
        cfg = self.config_var.get()

        th2s, th3s, th4s = [], [], []
        for th2 in np.linspace(0, 360, 361):
            res = vector_loop(a, b, c, d, th2)
            th3o, th3x, th4o, th4x = res
            th3 = th3o if cfg == "open" else th3x
            th4 = th4o if cfg == "open" else th4x
            if th3 is None:
                continue
            th2s.append(th2)
            th3s.append(th3)
            th4s.append(th4)

        win = tk.Toplevel(self.root)
        win.title("Full Cycle Analysis")
        win.configure(bg=DARK_BG)

        fig2, axes = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
        fig2.patch.set_facecolor(DARK_BG)
        for ax in axes:
            self._style_ax(ax)

        axes[0].plot(th2s, th3s, color=C_COUPLER, lw=2)
        axes[0].set_ylabel("θ₃ (°)", color=TEXT_PRI, fontfamily="monospace")
        axes[0].set_title("Coupler Angle vs Crank Angle", color=TEXT_PRI,
                          fontfamily="monospace")

        axes[1].plot(th2s, th4s, color=C_ROCKER, lw=2)
        axes[1].set_ylabel("θ₄ (°)", color=TEXT_PRI, fontfamily="monospace")
        axes[1].set_xlabel("θ₂ (°)", color=TEXT_PRI, fontfamily="monospace")
        axes[1].set_title("Rocker Angle vs Crank Angle", color=TEXT_PRI,
                          fontfamily="monospace")

        fig2.tight_layout(pad=2)
        c2 = FigureCanvasTkAgg(fig2, master=win)
        c2.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        c2.draw()


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    root = tk.Tk()
    app = FourBarApp(root)
    root.mainloop()
