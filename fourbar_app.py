"""
Multi-Linkage Analysis System
==============================
Supports: Four-Bar, Slider-Crank, Watt II Sixbar, 
Geared Fivebar, Engine/Compressor, Stephenson III Sixbar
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
from abc import ABC, abstractmethod

# ─────────────────────────────────────────────
#  LINKAGE BASE CLASS
# ─────────────────────────────────────────────

class LinkageMechanism(ABC):
    """Abstract base class for linkage mechanisms."""
    
    def __init__(self, name, link_labels):
        self.name = name
        self.link_labels = link_labels  # e.g., ["a (crank)", "b (coupler)", ...]
        
    @abstractmethod
    def solve_kinematics(self, params, input_angle, config="open"):
        """Solve kinematics. Returns dict with angles and positions."""
        pass
    
    @abstractmethod
    def get_default_params(self):
        """Return default link lengths."""
        pass
    
    @abstractmethod
    def draw_mechanism(self, ax, params, input_angle, config, trace=None, alpha=1.0):
        """Draw the mechanism on the plot."""
        pass


# ─────────────────────────────────────────────
#  FOUR-BAR LINKAGE
# ─────────────────────────────────────────────

class FourBarLinkage(LinkageMechanism):
    def __init__(self):
        super().__init__("Fourbar Linkage", 
                         ["a (crank)", "b (coupler)", "c (rocker)", "d (ground)"])
    
    def get_default_params(self):
        return {"a (crank)": 1.0, "b (coupler)": 2.2,
                "c (rocker)": 2.3, "d (ground)": 2.5}
    
    def solve_kinematics(self, params, th2_deg, config="open"):
        a, b, c, d = params["a (crank)"], params["b (coupler)"], \
                     params["c (rocker)"], params["d (ground)"]
        
        K1 = d / a
        K2 = d / c
        K3 = (d**2 + a**2 - b**2 + c**2) / (2 * a * c)

        A = np.cos(np.radians(th2_deg)) - K1 - K2 * np.cos(np.radians(th2_deg)) + K3
        B = -2 * np.sin(np.radians(th2_deg))
        C = K1 - (K2 + 1) * np.cos(np.radians(th2_deg)) + K3

        disc = B**2 - 4 * A * C
        if disc < 0:
            return None

        th4_open  = 2 * np.degrees(np.arctan((-B - np.sqrt(disc)) / (2 * A)))
        th4_cross = 2 * np.degrees(np.arctan((-B + np.sqrt(disc)) / (2 * A)))

        def th3(th4):
            val = (-d * np.sin(np.radians(th2_deg)) + c * np.sin(np.radians(th4))) / b
            val = np.clip(val, -1, 1)
            return np.degrees(np.arcsin(val))

        th4 = th4_open if config == "open" else th4_cross
        th3 = th3(th4)
        
        O2 = np.array([0.0, 0.0])
        O4 = np.array([d, 0.0])
        A_pt = O2 + a * np.array([np.cos(np.radians(th2_deg)), np.sin(np.radians(th2_deg))])
        B_pt = O4 + c * np.array([np.cos(np.radians(th4)), np.sin(np.radians(th4))])
        
        return {
            "angles": {"θ₂": th2_deg, "θ₃": th3, "θ₄": th4},
            "positions": {"O₂": O2, "A": A_pt, "B": B_pt, "O₄": O4},
            "links": {"a": (O2, A_pt), "b": (A_pt, B_pt), "c": (O4, B_pt), "d": (O2, O4)}
        }
    
    def draw_mechanism(self, ax, params, input_angle, config, trace=None, alpha=1.0):
        result = self.solve_kinematics(params, input_angle, config)
        if result is None:
            return None
        
        links = result["links"]
        for link_name, (p1, p2) in links.items():
            if link_name == "d":
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#8b949e", 
                       lw=2.5, ls="--", alpha=alpha, solid_capstyle="round", label="Ground (d)")
            elif link_name == "a":
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#58a6ff", 
                       lw=3, alpha=alpha, solid_capstyle="round", label="Crank (a)")
            elif link_name == "b":
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#3fb950", 
                       lw=3, alpha=alpha, solid_capstyle="round", label="Coupler (b)")
            elif link_name == "c":
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#f78166", 
                       lw=3, alpha=alpha, solid_capstyle="round", label="Rocker (c)")
        
        # Draw joints
        positions = result["positions"]
        joint_colors = {"O₂": "#8b949e", "A": "#58a6ff", "B": "#f78166", "O₄": "#8b949e"}
        for name, pt in positions.items():
            ax.plot(pt[0], pt[1], marker="o" if name.startswith("O") else "s", 
                   color=joint_colors[name], ms=9, mec="white", mew=1.2, 
                   alpha=alpha, zorder=5)
            ax.text(pt[0]+0.08, pt[1]+0.08, name, color="#e6edf3", fontsize=8, alpha=alpha)
        
        if trace:
            tx, ty = zip(*trace)
            ax.plot(tx, ty, color="#d2a8ff", lw=1, alpha=0.5, zorder=2)
        
        return result


# ─────────────────────────────────────────────
#  SLIDER-CRANK LINKAGE
# ─────────────────────────────────────────────

class SliderCrankLinkage(LinkageMechanism):
    def __init__(self):
        super().__init__("Fourbar Slider-Crank",
                         ["a (crank)", "b (coupler)", "offset"])
    
    def get_default_params(self):
        return {"a (crank)": 1.0, "b (coupler)": 2.5, "offset": 0.5}
    
    def solve_kinematics(self, params, th2_deg, config="open"):
        a = params["a (crank)"]
        b = params["b (coupler)"]
        e = params["offset"]
        
        th2_rad = np.radians(th2_deg)
        
        # Position of point A (end of crank)
        A = np.array([a * np.cos(th2_rad), a * np.sin(th2_rad)])
        
        # For slider-crank: coupler endpoint is constrained to horizontal line at y=e
        # A + b*[cos(th3), sin(th3)] has y-component = e
        # a*sin(th2) + b*sin(th3) = e
        sin_th3 = (e - a * np.sin(th2_rad)) / b
        
        if abs(sin_th3) > 1:
            return None
        
        th3 = np.degrees(np.arcsin(sin_th3))
        
        # Slider position B
        cos_th3 = np.sqrt(1 - sin_th3**2)
        B_x = a * np.cos(th2_rad) + b * cos_th3
        B = np.array([B_x, e])
        
        O2 = np.array([0.0, 0.0])
        
        return {
            "angles": {"θ₂": th2_deg, "θ₃": th3, "Slider": B_x},
            "positions": {"O₂": O2, "A": A, "B": B},
            "links": {"a": (O2, A), "b": (A, B)}
        }
    
    def draw_mechanism(self, ax, params, input_angle, config, trace=None, alpha=1.0):
        result = self.solve_kinematics(params, input_angle, config)
        if result is None:
            return None
        
        positions = result["positions"]
        O2, A, B = positions["O₂"], positions["A"], positions["B"]
        e = params["offset"]
        
        # Draw slider guide
        ax.plot([-1, B[0]+1], [e, e], color="#8b949e", lw=2, ls="--", alpha=alpha)
        
        # Draw crank
        ax.plot([O2[0], A[0]], [O2[1], A[1]], color="#58a6ff", lw=3, alpha=alpha, label="Crank (a)")
        
        # Draw coupler
        ax.plot([A[0], B[0]], [A[1], B[1]], color="#3fb950", lw=3, alpha=alpha, label="Coupler (b)")
        
        # Draw slider block
        size = 0.15
        rect = mpatches.Rectangle((B[0]-size, B[1]-size), size*2, size*2, 
                                  fill=True, color="#f78166", alpha=alpha)
        ax.add_patch(rect)
        
        # Draw joints
        ax.plot(O2[0], O2[1], marker="o", color="#8b949e", ms=9, mec="white", mew=1.2, 
               alpha=alpha, zorder=5)
        ax.plot(A[0], A[1], marker="s", color="#58a6ff", ms=9, mec="white", mew=1.2, 
               alpha=alpha, zorder=5)
        ax.plot(B[0], B[1], marker="s", color="#f78166", ms=9, mec="white", mew=1.2, 
               alpha=alpha, zorder=5)
        
        # Labels
        ax.text(O2[0]-0.15, O2[1]-0.15, "O₂", color="#e6edf3", fontsize=8, alpha=alpha)
        ax.text(A[0]+0.08, A[1]+0.08, "A", color="#e6edf3", fontsize=8, alpha=alpha)
        ax.text(B[0]+0.08, B[1]+0.08, "B", color="#e6edf3", fontsize=8, alpha=alpha)
        
        if trace:
            tx, ty = zip(*trace)
            ax.plot(tx, ty, color="#d2a8ff", lw=1, alpha=0.5, zorder=2, label="Slider trace")
        
        return result


# ─────────────────────────────────────────────
#  DUMMY LINKAGES FOR NOW
# ─────────────────────────────────────────────

class WattIISixbar(LinkageMechanism):
    def __init__(self):
        super().__init__("Watt II Sixbar",
                         ["a", "b", "c", "d", "e", "f"])
    
    def get_default_params(self):
        return {name: 1.0 + i*0.3 for i, name in enumerate(self.link_labels)}
    
    def solve_kinematics(self, params, th2_deg, config="open"):
        # Placeholder - implements basic 6-bar approximation
        return {
            "angles": {"θ₂": th2_deg},
            "positions": {},
            "links": {}
        }
    
    def draw_mechanism(self, ax, params, input_angle, config, trace=None, alpha=1.0):
        ax.text(0.5, 0.5, "Watt II Sixbar\n(Implementation in Progress)", 
               ha="center", va="center", transform=ax.transAxes, fontsize=12, color="#58a6ff")
        return None


class GearedFivebar(LinkageMechanism):
    def __init__(self):
        super().__init__("Geared Fivebar",
                         ["a", "b", "c", "d", "e"])
    
    def get_default_params(self):
        return {name: 1.0 + i*0.25 for i, name in enumerate(self.link_labels)}
    
    def solve_kinematics(self, params, th2_deg, config="open"):
        return {
            "angles": {"θ₂": th2_deg},
            "positions": {},
            "links": {}
        }
    
    def draw_mechanism(self, ax, params, input_angle, config, trace=None, alpha=1.0):
        ax.text(0.5, 0.5, "Geared Fivebar\n(Implementation in Progress)",
               ha="center", va="center", transform=ax.transAxes, fontsize=12, color="#58a6ff")
        return None


class EngineCompressor(LinkageMechanism):
    def __init__(self):
        super().__init__("Engine/Compressor",
                         ["a", "b", "c", "d"])
    
    def get_default_params(self):
        return {"a": 1.0, "b": 3.0, "c": 0.5, "d": 2.5}
    
    def solve_kinematics(self, params, th2_deg, config="open"):
        return {
            "angles": {"θ₂": th2_deg},
            "positions": {},
            "links": {}
        }
    
    def draw_mechanism(self, ax, params, input_angle, config, trace=None, alpha=1.0):
        ax.text(0.5, 0.5, "Engine/Compressor\n(Implementation in Progress)",
               ha="center", va="center", transform=ax.transAxes, fontsize=12, color="#58a6ff")
        return None


class StephensonIIISixbar(LinkageMechanism):
    def __init__(self):
        super().__init__("Stephenson III Sixbar",
                         ["a", "b", "c", "d", "e", "f"])
    
    def get_default_params(self):
        return {name: 1.0 + i*0.3 for i, name in enumerate(self.link_labels)}
    
    def solve_kinematics(self, params, th2_deg, config="open"):
        return {
            "angles": {"θ₂": th2_deg},
            "positions": {},
            "links": {}
        }
    
    def draw_mechanism(self, ax, params, input_angle, config, trace=None, alpha=1.0):
        ax.text(0.5, 0.5, "Stephenson III Sixbar\n(Implementation in Progress)",
               ha="center", va="center", transform=ax.transAxes, fontsize=12, color="#58a6ff")
        return None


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

# ─────────────────────────────────────────────
#  LINKAGE REGISTRY
# ─────────────────────────────────────────────

LINKAGES = {
    "Fourbar Linkage": FourBarLinkage(),
    "Slider-Crank": SliderCrankLinkage(),
    "Watt II Sixbar": WattIISixbar(),
    "Geared Fivebar": GearedFivebar(),
    "Engine/Compressor": EngineCompressor(),
    "Stephenson III Sixbar": StephensonIIISixbar(),
}

# ─────────────────────────────────────────────
#  MAIN APPLICATION
# ─────────────────────────────────────────────

class LinkageApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Multi-Linkage Analysis System")
        self.root.configure(bg=DARK_BG)
        self.root.geometry("1400x800")
        self.root.minsize(900, 600)

        self._anim = None
        self._anim_running = False
        self._frame_idx = 0
        
        # Current linkage type
        self.linkage_type = tk.StringVar(value="Fourbar Linkage")
        self.current_linkage = LINKAGES[self.linkage_type.get()]
        self.vars = {}

        self._build_ui()
        self._on_linkage_changed()
        self._plot_static()

    # ── UI CONSTRUCTION ──────────────────────────────

    def _build_ui(self):
        # ── left panel ──
        left = tk.Frame(self.root, bg=PANEL_BG, width=300)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(12, 0), pady=12)
        left.pack_propagate(False)

        self._title_label(left, "⚙  Multi-Linkage Analysis")
        
        # Linkage selector
        self._section(left, "LINKAGE TYPE")
        linkage_frame = tk.Frame(left, bg=PANEL_BG)
        linkage_frame.pack(fill=tk.X, padx=12, pady=4)
        
        linkage_menu = ttk.Combobox(linkage_frame, textvariable=self.linkage_type,
                                    values=list(LINKAGES.keys()), state="readonly",
                                    width=20, font=("Courier New", 9))
        linkage_menu.pack(fill=tk.X)
        linkage_menu.bind("<<ComboboxSelected>>", lambda _: self._on_linkage_changed())
        
        # Link lengths section
        self._section(left, "LINK LENGTHS")
        self.link_inputs_frame = tk.Frame(left, bg=PANEL_BG)
        self.link_inputs_frame.pack(fill=tk.X)

        # Input angle section
        self._section(left, "INPUT ANGLE  θ₂")
        self.th2_var = tk.DoubleVar(value=60.0)
        self._slider_row(left, self.th2_var, 0, 360)

        # Configuration section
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

        # Coupler trace option
        self._section(left, "COUPLER TRACE")
        self.trace_var = tk.BooleanVar(value=True)
        cb = tk.Checkbutton(left, text="Show trace",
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
        self.info_text = tk.Text(left, height=8, bg=INPUT_BG, fg=ACCENT2,
                                 font=("Courier New", 8), bd=0,
                                 insertbackground=TEXT_PRI, state=tk.DISABLED,
                                 relief=tk.FLAT)
        self.info_text.pack(fill=tk.BOTH, expand=True, padx=12, pady=4)

        # ── right canvas ──
        right = tk.Frame(self.root, bg=DARK_BG)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=12, pady=12)

        self.fig, self.ax = plt.subplots(figsize=(8, 6.5))
        self.fig.patch.set_facecolor(DARK_BG)
        self._style_ax(self.ax)

        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _on_linkage_changed(self):
        """Called when linkage type is changed."""
        self.current_linkage = LINKAGES[self.linkage_type.get()]
        self._rebuild_inputs()
        self._plot_static()
    
    def _rebuild_inputs(self):
        """Rebuild link length inputs based on current linkage."""
        # Clear old inputs
        for widget in self.link_inputs_frame.winfo_children():
            widget.destroy()
        
        self.vars = {}
        params = self.current_linkage.get_default_params()
        for label, val in params.items():
            self._input_row(self.link_inputs_frame, label, val)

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
                 font=("Courier New", 9), width=16, anchor="w").pack(side=tk.LEFT)
        var = tk.DoubleVar(value=default)
        key = label.split()[0]
        self.vars[key] = var
        e = tk.Entry(f, textvariable=var, bg=INPUT_BG, fg=TEXT_PRI,
                     insertbackground=TEXT_PRI, relief=tk.FLAT,
                     font=("Courier New", 9), width=7,
                     highlightthickness=1, highlightbackground=BORDER,
                     highlightcolor=ACCENT)
        e.pack(side=tk.LEFT, padx=4)

    def _slider_row(self, parent, var, from_, to):
        f = tk.Frame(parent, bg=PANEL_BG)
        f.pack(fill=tk.X, padx=12, pady=2)
        s = tk.Scale(f, variable=var, from_=from_, to=to, orient=tk.HORIZONTAL,
                     bg=PANEL_BG, fg=TEXT_PRI, troughcolor=INPUT_BG,
                     highlightthickness=0, sliderlength=16,
                     font=("Courier New", 9), length=180,
                     command=lambda _: self._plot_static())
        s.pack(side=tk.LEFT)
        tk.Label(f, textvariable=var, bg=PANEL_BG, fg=ACCENT,
                 font=("Courier New", 9), width=5).pack(side=tk.LEFT)

    def _btn(self, parent, text, cmd, color):
        tk.Button(parent, text=text, command=cmd,
                  bg=INPUT_BG, fg=color, activebackground=BORDER,
                  activeforeground=color, relief=tk.FLAT,
                  font=("Courier New", 9, "bold"),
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
        """Get current linkage parameters from input fields."""
        try:
            params = {}
            for key, var in self.vars.items():
                params[key] = float(var.get())
            
            # Need to map from variable keys to full label names
            linkage_defaults = self.current_linkage.get_default_params()
            result = {}
            for label in linkage_defaults.keys():
                label_key = label.split()[0]  # e.g., "a (crank)" -> "a"
                if label_key in params:
                    result[label] = params[label_key]
            return result if result else None
        except Exception:
            messagebox.showerror("Input Error", "Please enter valid numeric values.")
            return None

    def _update_info(self, result):
        """Update info panel with current results."""
        self.info_text.config(state=tk.NORMAL)
        self.info_text.delete("1.0", tk.END)
        
        if result is None:
            text = "No valid solution\nat current angle."
        else:
            lines = []
            if "angles" in result:
                lines.append("ANGLES:")
                for angle_name, val in result["angles"].items():
                    lines.append(f"  {angle_name} = {val:7.2f}°")
            
            if "positions" in result and result["positions"]:
                lines.append("─" * 24)
                lines.append("POSITIONS:")
                for pos_name, pt in result["positions"].items():
                    lines.append(f"  {pos_name} = ({pt[0]:.3f}, {pt[1]:.3f})")
            
            text = "\n".join(lines)
        
        self.info_text.insert(tk.END, text)
        self.info_text.config(state=tk.DISABLED)

    # ── ACTIONS ──────────────────────────────────────

    def _plot_static(self, *_):
        self._stop_anim()
        params = self._get_params()
        if params is None:
            return
        
        th2 = float(self.th2_var.get())
        cfg = self.config_var.get()
        
        # Draw the mechanism
        self.ax.cla()
        self._style_ax(self.ax)
        
        trace = None
        if self.trace_var.get():
            trace = self._compute_trace(params, cfg)
        
        result = self.current_linkage.draw_mechanism(
            self.ax, params, th2, cfg, trace=trace, alpha=1.0
        )
        
        self._update_info(result)
        
        linkage_name = self.linkage_type.get()
        self.ax.set_title(f"{linkage_name}  |  θ₂ = {th2:.1f}°  [{cfg}]",
                          color=TEXT_PRI, fontsize=11, fontfamily="monospace")
        self.ax.set_xlabel("X", fontfamily="monospace")
        self.ax.set_ylabel("Y", fontfamily="monospace")
        self.ax.set_aspect("equal")
        self.canvas.draw()

    def _compute_trace(self, params, cfg):
        """Compute coupler point trace for full 360°."""
        pts = []
        for th2 in np.linspace(0, 360, 360):
            result = self.current_linkage.solve_kinematics(params, th2, cfg)
            if result is None:
                continue
            
            if "positions" in result and result["positions"]:
                # Use first non-origin point for trace
                pos_dict = result["positions"]
                if "B" in pos_dict:
                    pts.append(pos_dict["B"])
        
        return pts if pts else None

    def _toggle_anim(self):
        if self._anim_running:
            self._stop_anim()
        else:
            self._start_anim()

    def _start_anim(self):
        params = self._get_params()
        if params is None:
            return
        
        th2_max = 360
        cfg = self.config_var.get()
        
        trace = None
        if self.trace_var.get():
            trace = self._compute_trace(params, cfg)
        
        self._anim_running = True
        self._frame_idx = 0
        
        def update(frame):
            if not self._anim_running:
                return
            th2 = (frame % 360)
            self.ax.cla()
            self._style_ax(self.ax)
            
            result = self.current_linkage.draw_mechanism(
                self.ax, params, th2, cfg, trace=trace, alpha=1.0
            )
            self._update_info(result)
            
            linkage_name = self.linkage_type.get()
            self.ax.set_title(f"Animating | {linkage_name} | θ₂ = {th2:.1f}°",
                              color=TEXT_PRI, fontsize=11, fontfamily="monospace")
            self.ax.set_aspect("equal")

        self._anim = animation.FuncAnimation(
            self.fig, update, frames=360,
            interval=30, repeat=True, blit=False)
        self.canvas.draw()

    def _stop_anim(self):
        if self._anim is not None:
            self._anim.event_source.stop()
            self._anim = None
        self._anim_running = False

    def _plot_cycle(self):
        """Open a separate window with angle plots for full crank rotation."""
        params = self._get_params()
        if params is None:
            return
        
        cfg = self.config_var.get()
        
        # Collect angle data
        data = {}
        th2_array = np.linspace(0, 360, 361)
        
        for th2 in th2_array:
            result = self.current_linkage.solve_kinematics(params, th2, cfg)
            if result is None:
                continue
            
            if "angles" in result:
                for angle_name, val in result["angles"].items():
                    if angle_name not in data:
                        data[angle_name] = []
                    data[angle_name].append(val)
        
        if not data:
            messagebox.showwarning("No Data", "Could not compute cycle data.")
            return
        
        # Create new window
        win = tk.Toplevel(self.root)
        win.title("Full Cycle Analysis")
        win.configure(bg=DARK_BG)
        win.geometry("800x600")
        
        # Create plot
        num_angles = len(data)
        fig2, axes = plt.subplots(num_angles, 1, figsize=(8, 2*num_angles), sharex=True)
        
        if num_angles == 1:
            axes = [axes]
        
        fig2.patch.set_facecolor(DARK_BG)
        
        colors = ["#58a6ff", "#3fb950", "#f78166", "#d2a8ff"]
        
        for idx, (angle_name, values) in enumerate(data.items()):
            ax = axes[idx]
            self._style_ax(ax)
            
            ax.plot(range(len(values)), values, color=colors[idx % len(colors)], lw=2)
            ax.set_ylabel(f"{angle_name} (°)", color=TEXT_PRI, fontfamily="monospace")
            ax.set_title(f"{angle_name} vs Input Angle", color=TEXT_PRI, fontfamily="monospace")
        
        axes[-1].set_xlabel("Frame", color=TEXT_PRI, fontfamily="monospace")
        fig2.tight_layout(pad=2)
        
        c2 = FigureCanvasTkAgg(fig2, master=win)
        c2.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        c2.draw()

# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    root = tk.Tk()
    app = LinkageApp(root)
    root.mainloop()
