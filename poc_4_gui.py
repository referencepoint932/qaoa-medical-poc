"""
GUI for PoC 4 — Medical Diagnosis Classification with QAOA

A tkinter-based interface that lets users interactively specify a patient
profile (traits via sliders/dropdowns, symptoms via checkboxes) and then
runs the QAOA simulation to find the most likely diagnosis.

All solver logic is imported from poc_4_diagnosis_qaoa_extended.py
(30 features: 12 traits + 18 symptoms) — this file only handles the
visual layer and threading.

Usage:
    python poc_4_gui.py
"""
from __future__ import annotations

import sys, os, threading

sys.path.insert(0, os.path.dirname(__file__))

import tkinter as tk
from tkinter import ttk
import numpy as np

# ── Import everything we need from the extended PoC ──────────────────
from poc_4_diagnosis_qaoa_extended import (
    TRAIT_NAMES,
    SYMPTOM_NAMES,
    ILLNESS_NAMES,
    WEIGHT_MATRIX,
    INTERACTION_MATRIX,
    M,
    D,
    BUDGET_PENALTY,
    NUM_TRAITS,
    NUM_SYMPTOMS,
    compute_compatibility_scores,
    build_qubo,
    qubo_to_ising,
    decode_diagnosis,
    diagnosis_score,
)

# ── Colour palette ───────────────────────────────────────────────────
BG          = "#1e1e2e"
BG_FRAME    = "#282840"
BG_INPUT    = "#313152"
FG          = "#cdd6f4"
FG_DIM      = "#7f849c"
ACCENT      = "#89b4fa"
ACCENT2     = "#a6e3a1"
ACCENT3     = "#f9e2af"
RED         = "#f38ba8"
BAR_COLOURS = ["#89b4fa", "#a6e3a1", "#f9e2af", "#f38ba8", "#cba6f7"]

BLOOD_TYPES      = {"O": 0.0, "A": 0.33, "B": 0.67, "AB": 1.0}
BLOOD_TYPE_ORDER = ["O", "A", "B", "AB"]

# Trait definitions: (label, default_raw, lo, hi, fmt, unit, normalise_fn)
# normalise_fn converts the raw slider value to [0,1] matching the extended PoC.
TRAIT_DEFS = [
    # Blood Type handled separately (radio buttons)
    ("BMI",              33.0,  15,  40,  "{:.1f}", "kg/m²",  lambda v: (v - 15) / 25),
    ("Age",              55.0,   0, 100,  "{:.0f}", "years",  lambda v: v / 100),
    ("Blood Pressure",  170.0,  80, 200,  "{:.0f}", "mmHg",   lambda v: (v - 80) / 120),
    ("Heart Rate",      120.0,  40, 200,  "{:.0f}", "bpm",    lambda v: (v - 40) / 160),
    ("Blood Glucose",   180.0,  60, 360,  "{:.0f}", "mg/dL",  lambda v: (v - 60) / 300),
    ("Cholesterol",     240.0, 100, 300,  "{:.0f}", "mg/dL",  lambda v: (v - 100) / 200),
    ("Creatinine",        0.95, 0.5, 2.0, "{:.2f}", "mg/dL",  lambda v: (v - 0.5) / 1.5),
    ("Hemoglobin",       14.0,  8,  18,   "{:.1f}", "g/dL",   lambda v: (v - 8) / 10),
    ("WBC Count",         8.4,  3,  15,   "{:.1f}", "k/µL",   lambda v: (v - 3) / 12),
    ("Platelet Count",  293.0, 100, 450,  "{:.0f}", "k/µL",   lambda v: (v - 100) / 350),
    ("Oxygen Saturation", 94.0, 85, 100,  "{:.0f}", "%",      lambda v: (v - 85) / 15),
]

# Default symptom values matching the extended patient profile
# Indices: 0=Fever 1=Fatigue 2=ChestPain 3=SOB 4=Headache 5=Nausea
#          6=Dizziness 7=JointPain 8=MuscleWeakness 9=AbdominalPain
#         10=Diarrhea 11=Cough 12=Swelling 13=WeightLoss 14=NightSweats
#         15=BlurredVision 16=Palpitations 17=SkinRash
DEFAULT_SYMPTOMS = [0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0]

# ──────────────────────────────────────────────────────────────────────
# Main Application
# ──────────────────────────────────────────────────────────────────────


class DiagnosisApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("PoC 4 — QAOA Medical Diagnosis (30 features)")
        self.configure(bg=BG)
        self.minsize(1060, 800)
        self.geometry("1200x900")

        style = ttk.Style(self)
        style.theme_use("clam")
        self._configure_styles(style)

        # ── Variables ────────────────────────────────────────────────
        self.blood_type_var = tk.StringVar(value="A")
        self.trait_vars: list[tk.DoubleVar] = []
        for _label, default, *_ in TRAIT_DEFS:
            self.trait_vars.append(tk.DoubleVar(value=default))

        self.symptom_vars: list[tk.IntVar] = [tk.IntVar(value=0) for _ in SYMPTOM_NAMES]
        for i, v in enumerate(DEFAULT_SYMPTOMS):
            self.symptom_vars[i].set(v)

        self.budget_var = tk.IntVar(value=D)

        self._build_ui()

    # ── Style configuration ──────────────────────────────────────────

    def _configure_styles(self, s: ttk.Style):
        s.configure(".", background=BG, foreground=FG, font=("Segoe UI", 10))
        s.configure("TFrame", background=BG_FRAME)
        s.configure("TLabel", background=BG_FRAME, foreground=FG)
        s.configure("TLabelframe", background=BG_FRAME, foreground=ACCENT)
        s.configure("TLabelframe.Label", background=BG_FRAME, foreground=ACCENT,
                     font=("Segoe UI", 11, "bold"))
        s.configure("TCheckbutton", background=BG_FRAME, foreground=FG)
        s.map("TCheckbutton",
               background=[("active", BG_FRAME)],
               foreground=[("active", ACCENT)])
        s.configure("Accent.TButton",
                     background=ACCENT, foreground="#11111b",
                     font=("Segoe UI", 11, "bold"), padding=(16, 8))
        s.map("Accent.TButton",
               background=[("active", ACCENT2), ("disabled", FG_DIM)])
        s.configure("TScale", background=BG_FRAME, troughcolor=BG_INPUT)
        s.configure("Header.TLabel", font=("Segoe UI", 14, "bold"),
                     foreground=ACCENT, background=BG)
        s.configure("Sub.TLabel", font=("Segoe UI", 9), foreground=FG_DIM,
                     background=BG)
        s.configure("TCombobox", fieldbackground=BG_INPUT, background=BG_INPUT,
                     foreground=FG, selectbackground=ACCENT)
        s.configure("TRadiobutton", background=BG_FRAME, foreground=FG)
        s.map("TRadiobutton",
               background=[("active", BG_FRAME)],
               foreground=[("active", ACCENT)])

    # ── UI construction ──────────────────────────────────────────────

    def _build_ui(self):
        # Header
        hdr = ttk.Label(self, text="⚕  QAOA Medical Diagnosis Simulator",
                         style="Header.TLabel")
        hdr.pack(pady=(12, 0))
        sub = ttk.Label(self, text="30-feature patient profile (12 traits + 18 symptoms). "
                        "Run the quantum simulation to find the most likely diagnoses.",
                        style="Sub.TLabel")
        sub.pack(pady=(0, 8))

        # Main paned: left = inputs (scrollable), right = results
        pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        pane.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        # Left side: scrollable frame
        left_outer = ttk.Frame(pane)
        left_canvas = tk.Canvas(left_outer, bg=BG_FRAME, highlightthickness=0, width=380)
        left_scrollbar = ttk.Scrollbar(left_outer, orient=tk.VERTICAL,
                                        command=left_canvas.yview)
        left_inner = ttk.Frame(left_canvas, padding=10)
        left_inner.bind("<Configure>",
                        lambda e: left_canvas.configure(scrollregion=left_canvas.bbox("all")))
        left_canvas.create_window((0, 0), window=left_inner, anchor="nw")
        left_canvas.configure(yscrollcommand=left_scrollbar.set)

        left_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        left_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Enable mouse-wheel scrolling on the left panel
        def _on_mousewheel(event):
            left_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        left_canvas.bind_all("<MouseWheel>", _on_mousewheel)

        right = ttk.Frame(pane, padding=10)
        pane.add(left_outer, weight=1)
        pane.add(right, weight=2)

        self._build_inputs(left_inner)
        self._build_results(right)

    # ── Left panel: patient profile ─────────────────────────────────

    def _build_inputs(self, parent: ttk.Frame):
        # ── Traits ──
        traits_frame = ttk.LabelFrame(parent, text="  Patient Traits  ", padding=10)
        traits_frame.pack(fill=tk.X, pady=(0, 10))

        # Blood Type — radio buttons
        row = ttk.Frame(traits_frame)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text="Blood Type", width=18, anchor="w").pack(side=tk.LEFT)
        for bt in BLOOD_TYPE_ORDER:
            ttk.Radiobutton(row, text=bt, variable=self.blood_type_var,
                            value=bt).pack(side=tk.LEFT, padx=4)

        # All numeric traits from TRAIT_DEFS
        for i, (label, _default, lo, hi, fmt, unit, _norm) in enumerate(TRAIT_DEFS):
            self._add_slider(traits_frame, label, self.trait_vars[i],
                             lo, hi, fmt=fmt, unit=unit)

        # ── Symptoms ──
        sym_frame = ttk.LabelFrame(parent, text="  Symptoms  ", padding=10)
        sym_frame.pack(fill=tk.X, pady=(0, 10))

        # Two-column layout for 18 symptoms
        for i, name in enumerate(SYMPTOM_NAMES):
            r, c = divmod(i, 2)
            ttk.Checkbutton(sym_frame, text=name,
                            variable=self.symptom_vars[i]).grid(
                                row=r, column=c, sticky="w", pady=1, padx=(0, 10))

        # ── Solver settings ──
        opt_frame = ttk.LabelFrame(parent, text="  Solver Settings  ", padding=10)
        opt_frame.pack(fill=tk.X, pady=(0, 10))

        row = ttk.Frame(opt_frame)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text="Max diagnoses (D)", width=18, anchor="w").pack(side=tk.LEFT)
        spin = ttk.Spinbox(row, from_=1, to=M, textvariable=self.budget_var,
                           width=4, font=("Segoe UI", 10))
        spin.pack(side=tk.LEFT)

        # ── Run button ──
        self.run_btn = ttk.Button(parent, text="▶  Run QAOA Diagnosis",
                                  style="Accent.TButton",
                                  command=self._on_run)
        self.run_btn.pack(fill=tk.X, pady=(6, 0), ipady=4)

        self.status_label = ttk.Label(parent, text="", style="Sub.TLabel")
        self.status_label.pack(anchor="w", pady=(4, 0))

    def _add_slider(self, parent, label: str, var: tk.DoubleVar,
                    lo: float, hi: float, fmt: str = "{:.2f}", unit: str = ""):
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=4)
        ttk.Label(row, text=label, width=18, anchor="w").pack(side=tk.LEFT)
        val_label = ttk.Label(row, text="", width=10, anchor="e")
        val_label.pack(side=tk.RIGHT)

        scale = ttk.Scale(row, from_=lo, to=hi, variable=var, orient=tk.HORIZONTAL)
        scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 4))

        def _update(*_):
            val_label.config(text=fmt.format(var.get()) + (" " + unit if unit else ""))
        var.trace_add("write", _update)
        _update()

    # ── Right panel: results ─────────────────────────────────────────

    def _build_results(self, parent: ttk.Frame):
        title = ttk.Label(parent, text="Diagnosis Results",
                          font=("Segoe UI", 12, "bold"),
                          foreground=ACCENT, background=BG_FRAME)
        title.pack(anchor="w", pady=(0, 6))

        # Canvas for bar charts
        self.canvas = tk.Canvas(parent, bg=BG_FRAME, highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Placeholder text
        self.canvas.create_text(
            20, 30, anchor="nw",
            text="Configure the patient profile on the left,\n"
                 "then press ▶ Run QAOA Diagnosis.",
            fill=FG_DIM, font=("Segoe UI", 11))

    # ── Build the patient profile vector from GUI state ──────────────

    def _build_profile(self) -> np.ndarray:
        bt_val = BLOOD_TYPES[self.blood_type_var.get()]
        traits = [bt_val]
        for i, (_label, _default, _lo, _hi, _fmt, _unit, norm) in enumerate(TRAIT_DEFS):
            traits.append(norm(self.trait_vars[i].get()))
        symptoms = [v.get() for v in self.symptom_vars]
        return np.array(traits + symptoms, dtype=float)

    # ── Run the solver ───────────────────────────────────────────────

    def _on_run(self):
        self.run_btn.config(state="disabled")
        self.status_label.config(text="⏳ Running QAOA … (this may take a moment)")
        self.canvas.delete("all")
        self.canvas.create_text(
            20, 30, anchor="nw",
            text="Running QAOA solver …", fill=ACCENT,
            font=("Segoe UI", 11, "italic"))
        self.update_idletasks()

        profile = self._build_profile()
        budget  = self.budget_var.get()

        thread = threading.Thread(target=self._run_solver,
                                  args=(profile, budget), daemon=True)
        thread.start()

    def _run_solver(self, profile: np.ndarray, budget: int):
        """Runs solver in a background thread, posts results back to GUI."""
        try:
            scores = compute_compatibility_scores(profile, WEIGHT_MATRIX)
            Q = build_qubo(scores)
            hamiltonian, offset = qubo_to_ising(Q)

            # QAOA
            from qiskit_algorithms.minimum_eigensolvers import QAOA
            from qiskit_algorithms.optimizers import COBYLA
            from qiskit.primitives import StatevectorSampler as Sampler
            from qiskit_algorithms.utils import algorithm_globals
            algorithm_globals.random_seed = 33

            sampler = Sampler()
            qaoa = QAOA(sampler=sampler,
                        optimizer=COBYLA(maxiter=300),
                        reps=2)
            result = qaoa.compute_minimum_eigenvalue(hamiltonian)

            best_bs    = result.best_measurement["bitstring"][::-1]  # little→big endian
            best_value = result.best_measurement["value"] + offset

            # Brute-force comparison
            from itertools import combinations
            bf_best_obj   = float("inf")
            bf_best_combo = []
            bf_all        = []
            for combo in combinations(range(M), budget):
                bs = ["0"] * M
                for k in combo:
                    bs[k] = "1"
                bs_str = "".join(bs)
                obj = diagnosis_score(bs_str, scores)
                names = [ILLNESS_NAMES[k] for k in combo]
                bf_all.append((names, obj))
                if obj < bf_best_obj:
                    bf_best_obj   = obj
                    bf_best_combo = names

            # Softmax ranking
            exp_s = np.exp(scores - np.max(scores))
            probs = exp_s / exp_s.sum()

            # Post results back to GUI thread
            self.after(0, self._display_results, {
                "scores":      scores,
                "qaoa_bs":     best_bs,
                "qaoa_value":  best_value,
                "qaoa_diag":   decode_diagnosis(best_bs),
                "bf_best":     bf_best_combo,
                "bf_best_obj": bf_best_obj,
                "bf_all":      bf_all,
                "probs":       probs,
                "budget":      budget,
            })
        except Exception as exc:
            self.after(0, self._display_error, str(exc))

    # ── Display results on the canvas ────────────────────────────────

    def _display_results(self, r: dict):
        c = self.canvas
        c.delete("all")
        self.run_btn.config(state="normal")
        self.status_label.config(text="✓ Done")

        y = 10
        W = max(c.winfo_width(), 580)

        # ── Section: Compatibility Scores ──
        y = self._section(c, y, "Compatibility Scores  (c_k = W · p)")
        scores = r["scores"]
        max_score = max(abs(s) for s in scores) if any(scores) else 1.0
        for k in range(M):
            name = ILLNESS_NAMES[k]
            val  = scores[k]
            bw   = int((val / max_score) * (W - 300)) if max_score else 0
            bw   = max(bw, 2)
            colour = BAR_COLOURS[k % len(BAR_COLOURS)]
            c.create_text(20, y + 2, anchor="nw", text=name, fill=FG,
                          font=("Segoe UI", 9))
            c.create_rectangle(220, y, 220 + bw, y + 16, fill=colour, outline="")
            c.create_text(226 + bw, y + 2, anchor="nw",
                          text=f"{val:.3f}", fill=FG_DIM, font=("Segoe UI", 9))
            y += 22
        y += 8

        # ── Section: QAOA Result ──
        y = self._section(c, y, "QAOA Diagnosis")
        qaoa_diag = r["qaoa_diag"]
        c.create_text(20, y, anchor="nw",
                      text=f"Bitstring: {r['qaoa_bs']}     Eigenvalue: {r['qaoa_value']:.4f}",
                      fill=FG_DIM, font=("Consolas", 9))
        y += 20
        if qaoa_diag:
            for illness in qaoa_diag:
                idx = ILLNESS_NAMES.index(illness)
                c.create_text(30, y, anchor="nw",
                              text=f"•  {illness}  (score {scores[idx]:.3f})",
                              fill=ACCENT2, font=("Segoe UI", 10, "bold"))
                y += 20
        else:
            c.create_text(30, y, anchor="nw",
                          text="⚠  Empty diagnosis — try increasing D or QAOA reps.",
                          fill=RED, font=("Segoe UI", 10))
            y += 20
        y += 8

        # ── Section: Brute-Force Optimal ──
        y = self._section(c, y, f"Brute-Force Optimal (D={r['budget']})")
        for illness in r["bf_best"]:
            idx = ILLNESS_NAMES.index(illness)
            c.create_text(30, y, anchor="nw",
                          text=f"•  {illness}  (score {scores[idx]:.3f})",
                          fill=ACCENT3, font=("Segoe UI", 10, "bold"))
            y += 20

        match = set(qaoa_diag) == set(r["bf_best"])
        c.create_text(30, y + 4, anchor="nw",
                      text=("✓  QAOA matches optimal" if match
                            else "✗  QAOA differs from optimal"),
                      fill=ACCENT2 if match else RED,
                      font=("Segoe UI", 9, "italic"))
        y += 28

        # ── Section: All D-subsets ──
        y = self._section(c, y, f"All D={r['budget']} Diagnosis Sets")
        for names, obj in r["bf_all"]:
            is_best = (names == r["bf_best"])
            marker  = " ◀ best" if is_best else ""
            colour  = ACCENT2 if is_best else FG_DIM
            short   = ", ".join(n.split()[0] for n in names)
            c.create_text(30, y, anchor="nw",
                          text=f"{short:40s}  obj={obj:+.3f}{marker}",
                          fill=colour, font=("Consolas", 9))
            y += 17
        y += 8

        # ── Section: Likelihood Ranking ──
        y = self._section(c, y, "Illness Likelihood Ranking (softmax)")
        probs = r["probs"]
        order = np.argsort(-probs)
        for rank, k in enumerate(order, 1):
            name  = ILLNESS_NAMES[k]
            p     = probs[k]
            bw    = int(p * (W - 340))
            colour = BAR_COLOURS[k % len(BAR_COLOURS)]
            c.create_text(20, y + 2, anchor="nw",
                          text=f"{rank}. {name}", fill=FG,
                          font=("Segoe UI", 9))
            c.create_rectangle(220, y, 220 + bw, y + 16, fill=colour, outline="")
            c.create_text(226 + bw, y + 2, anchor="nw",
                          text=f"{p:.1%}", fill=FG_DIM, font=("Segoe UI", 9))
            y += 22
        y += 10

        # Expand canvas scroll region
        c.config(scrollregion=(0, 0, W, y + 20))

    def _section(self, c: tk.Canvas, y: int, title: str) -> int:
        """Draw a section header on the canvas, return new y."""
        c.create_text(14, y, anchor="nw", text=title, fill=ACCENT,
                      font=("Segoe UI", 10, "bold"))
        y += 20
        c.create_line(14, y, 560, y, fill=FG_DIM, dash=(2, 4))
        y += 8
        return y

    def _display_error(self, msg: str):
        self.canvas.delete("all")
        self.run_btn.config(state="normal")
        self.status_label.config(text="✗ Error")
        self.canvas.create_text(
            20, 30, anchor="nw",
            text=f"Error running solver:\n\n{msg}",
            fill=RED, font=("Segoe UI", 10))


# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = DiagnosisApp()
    app.mainloop()
