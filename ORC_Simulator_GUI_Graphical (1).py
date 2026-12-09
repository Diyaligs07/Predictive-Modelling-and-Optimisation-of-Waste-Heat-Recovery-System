"""
HFC-245fa ORC Simulator — GUI
Keep ORC_Simulator_GUI.py and ORC_Simulator_User_Input.py in the same folder.

Install:
    pip install numpy scipy CoolProp matplotlib

Run:
    python ORC_Simulator_GUI.py
"""

import csv
import sys
import traceback
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_FILE = HERE / "ORC_Simulator_User_Input.py"
if not MODEL_FILE.exists():
    raise FileNotFoundError(
        "ORC_Simulator_User_Input.py must be in the same folder as this GUI."
    )

sys.path.insert(0, str(HERE))
from ORC_Simulator_User_Input import (
    ORCModel, validate_config, calibrate_model,
    run_airflow_study, run_reference_trends
)


class ORCGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("HFC-245fa ORC Simulator")
        self.geometry("1350x850")
        self.minsize(1100, 700)

        self.model = None
        self.nominal = None
        self.airflow_rows = []
        self.trends = {}

        self.vars = {}
        self._style()
        self._header()
        self._tabs()
        self._defaults()

    def _style(self):
        s = ttk.Style(self)
        try:
            s.theme_use("clam")
        except tk.TclError:
            pass
        s.configure("Title.TLabel", font=("Segoe UI", 20, "bold"))
        s.configure("Sub.TLabel", font=("Segoe UI", 10))
        s.configure("Run.TButton", font=("Segoe UI", 11, "bold"), padding=10)
        s.configure("Treeview", rowheight=26)

    def _header(self):
        f = ttk.Frame(self, padding=(18, 12, 18, 8))
        f.pack(fill="x")
        left = ttk.Frame(f)
        left.pack(side="left", fill="x", expand=True)
        ttk.Label(left, text="HFC-245fa ORC Simulator",
                  style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            left,
            text="User-input thermodynamic model • finite-UA HX • coupled condenser • fan power • exergy",
            style="Sub.TLabel"
        ).pack(anchor="w", pady=(3, 0))
        ttk.Button(
            f, text="▶  RUN SIMULATION", style="Run.TButton",
            command=self.run
        ).pack(side="right")

    def _tabs(self):
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=15, pady=8)

        self.input_tab = ttk.Frame(self.nb)
        self.study_tab = ttk.Frame(self.nb)
        self.result_tab = ttk.Frame(self.nb)
        self.audit_tab = ttk.Frame(self.nb)
        self.plot_tab = ttk.Frame(self.nb)

        for tab, name in [
            (self.input_tab, "Model Inputs"),
            (self.study_tab, "Studies & Options"),
            (self.result_tab, "Results"),
            (self.audit_tab, "Physics & Exergy"),
            (self.plot_tab, "Plots"),
        ]:
            self.nb.add(tab, text=f"  {name}  ")

        self._input_tab()
        self._study_tab()
        self._result_tab()
        self._audit_tab()
        self._plot_tab()

        self.status = tk.StringVar(value="Ready.")
        ttk.Label(self, textvariable=self.status, padding=(16, 4)).pack(fill="x")

    def _group(self, parent, title, row, col, colspan=1):
        g = ttk.LabelFrame(parent, text=title, padding=12)
        g.grid(row=row, column=col, columnspan=colspan,
               sticky="nsew", padx=7, pady=7)
        return g

    def _field(self, parent, row, key, label, default, unit=""):
        ttk.Label(parent, text=label).grid(
            row=row, column=0, sticky="w", pady=4
        )
        v = tk.StringVar(value=str(default))
        self.vars[key] = v
        ttk.Entry(parent, textvariable=v, width=22).grid(
            row=row, column=1, sticky="ew", padx=8, pady=4
        )
        if unit:
            ttk.Label(parent, text=unit).grid(
                row=row, column=2, sticky="w", pady=4
            )
        parent.columnconfigure(1, weight=1)

    def _check(self, parent, row, key, label, default=True):
        v = tk.BooleanVar(value=default)
        self.vars[key] = v
        ttk.Checkbutton(parent, text=label, variable=v).grid(
            row=row, column=0, columnspan=3, sticky="w", pady=4
        )

    def _listfield(self, parent, row, key, label, default, unit=""):
        self._field(parent, row, key, label, default, unit)

    def _input_tab(self):
        self.input_tab.columnconfigure(0, weight=1)
        self.input_tab.columnconfigure(1, weight=1)

        g = self._group(self.input_tab, "Heat Source / Exhaust", 0, 0)
        self._field(g, 0, "fluid", "Working fluid", "R245fa")
        self._field(g, 1, "T_ex_in", "Exhaust inlet temperature", 650, "K")
        self._field(g, 2, "m_dot_ex", "Exhaust mass flow", 5.7, "kg/s")
        self._field(g, 3, "cp_ex", "Exhaust cp", 1.07, "kJ/kg-K")

        g = self._group(self.input_tab, "ORC Design", 0, 1)
        self._field(g, 0, "T_evap", "Evaporation temperature", 400, "K")
        self._field(g, 1, "eta_t", "Turbine efficiency", 0.80, "0–1")
        self._field(g, 2, "eta_p", "Pump efficiency", 0.75, "0–1")
        ttk.Label(
            g,
            text="P3, h3, s3 and all other thermodynamic properties are calculated by CoolProp.",
            wraplength=480
        ).grid(row=3, column=0, columnspan=3, sticky="w", pady=12)

        g = self._group(self.input_tab, "Cooling Air / Condenser", 1, 0)
        self._field(g, 0, "T_ambient", "Ambient / air inlet", 279.15, "K")
        self._field(g, 1, "cp_air", "Cooling-air cp", 1.005, "kJ/kg-K")
        self._field(g, 2, "m_air_ref", "Reference air flow", 37.5, "kg/s")
        self._field(g, 3, "UA_cond_ref", "Reference condenser UA", 25, "kW/K")
        self._field(g, 4, "n_UA", "UA airflow exponent", 0.80)

        g = self._group(self.input_tab, "Evaporator + Fan", 1, 1)
        self._field(g, 0, "UA_evap", "Evaporator UA", 5, "kW/K")
        self._field(g, 1, "W_fan_ref", "Fan power at reference flow", 5, "kW")
        self._field(g, 2, "fan_exponent", "Fan-power exponent", 3.0)

        g = self._group(self.input_tab, "Nominal Calibration", 2, 0)
        self._field(g, 0, "W_net_target", "Target system power", 100, "kW")
        self._field(g, 1, "eta_sys_target", "Target system efficiency", 0.097, "fraction")
        self._check(g, 2, "run_calibration", "Fit evaporator/condenser UA to targets", True)

        g = self._group(self.input_tab, "Exergy Reference", 2, 1)
        self._check(g, 0, "use_ambient_as_T0", "Use ambient temperature as T₀", True)
        self._field(g, 1, "T0", "Dead-state T₀", 279.15, "K")
        ttk.Label(g, text="T₀ is disabled automatically when ambient is selected.").grid(
            row=2, column=0, columnspan=3, sticky="w", pady=5
        )

    def _study_tab(self):
        self.study_tab.columnconfigure(0, weight=1)
        g = self._group(self.study_tab, "Cooling-Airflow Study", 0, 0)
        self._check(g, 0, "run_airflow", "Run airflow study", True)
        self._listfield(
            g, 1, "airflows", "Airflow points",
            "18,20,25,30,35,37.5,40,45,50,60,70,80,95", "kg/s"
        )

        g = self._group(self.study_tab, "Reference / Literature Trend Checks", 1, 0)
        self._check(g, 0, "run_trends", "Run reference trend checks", True)
        self._listfield(g, 1, "T_points", "Exhaust temperatures", "610,620,630,640,650", "K")
        self._listfield(g, 2, "m_points", "Exhaust mass flows", "4.4,4.8,5.2,5.7,6.0", "kg/s")
        self._listfield(g, 3, "Tamb_points", "Ambient temperatures", "6,15,25,35,45,67", "°C")

        g = self._group(self.study_tab, "Output", 2, 0)
        self._check(g, 0, "run_exergy", "Run exergy + physical consistency audit", True)
        self._check(g, 1, "export_csv", "Export study data to CSV", True)

        g = self._group(self.study_tab, "Workflow", 3, 0)
        ttk.Label(
            g,
            text=(
                "INPUTS → validation → CoolProp properties → finite-UA evaporator → "
                "pump → turbine → coupled condenser → fan → performance → "
                "optimization/studies → exergy audit."
            ),
            wraplength=900,
            justify="left"
        ).pack(anchor="w")

    def _result_tab(self):
        self.result_tab.columnconfigure(0, weight=1)
        self.result_tab.rowconfigure(1, weight=1)

        cards = ttk.Frame(self.result_tab, padding=10)
        cards.grid(row=0, column=0, sticky="ew")
        for i in range(6):
            cards.columnconfigure(i, weight=1)

        self.cards = {}
        for i, (key, title, unit) in enumerate([
            ("W_system", "System Net Power", "kW"),
            ("eta_sys", "System Efficiency", "%"),
            ("Wnet", "ORC Net Power", "kW"),
            ("Q_evap", "Evaporator Duty", "kW"),
            ("m_wf", "Working-Fluid Flow", "kg/s"),
            ("T_cond", "Condenser Temperature", "°C"),
        ]):
            f = ttk.LabelFrame(cards, text=title, padding=8)
            f.grid(row=0, column=i, sticky="nsew", padx=4)
            lab = ttk.Label(f, text="—", font=("Segoe UI", 15, "bold"))
            lab.pack()
            ttk.Label(f, text=unit).pack()
            self.cards[key] = lab

        table = ttk.LabelFrame(self.result_tab, text="Nominal Operating Point", padding=8)
        table.grid(row=1, column=0, sticky="nsew", padx=10, pady=5)
        table.rowconfigure(0, weight=1)
        table.columnconfigure(0, weight=1)

        self.tree = ttk.Treeview(table, columns=("p", "v", "u"), show="headings")
        for c, h, w in [("p", "Parameter", 360), ("v", "Value", 220), ("u", "Unit", 160)]:
            self.tree.heading(c, text=h)
            self.tree.column(c, width=w)
        self.tree.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=sb.set)

        buttons = ttk.Frame(self.result_tab, padding=8)
        buttons.grid(row=2, column=0, sticky="ew")
        ttk.Button(buttons, text="Save Nominal CSV", command=self.save_nominal).pack(side="left")
        ttk.Button(buttons, text="Clear", command=self.clear).pack(side="left", padx=8)

    def _audit_tab(self):
        self.audit = tk.Text(
            self.audit_tab, wrap="word", font=("Consolas", 10)
        )
        self.audit.pack(fill="both", expand=True, padx=10, pady=10)
        self.audit.configure(state="disabled")

    def _plot_tab(self):
        # Graphical analysis workspace. Each page is generated from the
        # same model results already calculated by the physics layer.
        self.plot_label = ttk.Label(
            self.plot_tab,
            text="Run the simulation to populate the graphical analysis dashboard.",
            font=("Segoe UI", 10, "bold")
        )
        self.plot_label.pack(pady=(8, 3))

        self.plot_nb = ttk.Notebook(self.plot_tab)
        self.plot_nb.pack(fill="both", expand=True, padx=10, pady=5)

        self.plot_pages = {}
        for name in [
            "Overview", "Airflow", "Heat Source",
            "Ambient", "Exergy", "Cycle States"
        ]:
            frame = ttk.Frame(self.plot_nb)
            self.plot_nb.add(frame, text=f"  {name}  ")
            self.plot_pages[name] = frame

        self.plot_canvases = {}

    def _defaults(self):
        self._sync_t0()

    def _sync_t0(self):
        # Keep this simple; T0 is read from GUI only if ambient checkbox is off.
        pass

    def _float(self, key):
        return float(self.vars[key].get())

    def _bool(self, key):
        return bool(self.vars[key].get())

    def _list(self, key):
        vals = [x.strip() for x in self.vars[key].get().split(",") if x.strip()]
        if not vals:
            raise ValueError(f"{key} cannot be empty.")
        return np.array([float(x) for x in vals], dtype=float)

    def config(self):
        Tamb = self._float("T_ambient")
        T0 = Tamb if self._bool("use_ambient_as_T0") else self._float("T0")
        return {
            "fluid": self.vars["fluid"].get().strip(),
            "T_ex_in": self._float("T_ex_in"),
            "m_dot_ex": self._float("m_dot_ex"),
            "cp_ex": self._float("cp_ex"),
            "T_evap": self._float("T_evap"),
            "eta_t": self._float("eta_t"),
            "eta_p": self._float("eta_p"),
            "T_ambient": Tamb,
            "cp_air": self._float("cp_air"),
            "m_air_ref": self._float("m_air_ref"),
            "UA_cond_ref": self._float("UA_cond_ref"),
            "n_UA": self._float("n_UA"),
            "UA_evap": self._float("UA_evap"),
            "W_fan_ref": self._float("W_fan_ref"),
            "fan_exponent": self._float("fan_exponent"),
            "W_net_target": self._float("W_net_target"),
            "eta_sys_target": self._float("eta_sys_target"),
            "run_calibration": self._bool("run_calibration"),
            "T0": T0,
            "run_airflow_study": self._bool("run_airflow"),
            "airflow_values": self._list("airflows"),
            "run_wei_trends": self._bool("run_trends"),
            "exhaust_temperature_points": self._list("T_points"),
            "exhaust_flow_points": self._list("m_points"),
            "ambient_points_C": self._list("Tamb_points"),
            "run_exergy": self._bool("run_exergy"),
            "export_csv": self._bool("export_csv"),
        }

    def run(self):
        try:
            self.status.set("Running…")
            self.update_idletasks()

            c = self.config()
            errors = validate_config(c)
            if errors:
                raise ValueError("\n".join("• " + e for e in errors))

            self.model = ORCModel(c)
            r = self.model.operating_point(self.model.m_air_ref)
            if r is None:
                raise RuntimeError("No feasible nominal operating point.")

            if c["run_calibration"]:
                r = calibrate_model(self.model)

            self.nominal = r

            self.airflow_rows = (
                run_airflow_study(self.model, c["airflow_values"])
                if c["run_airflow_study"] else []
            )

            self.trends = (
                run_reference_trends(self.model, c)
                if c["run_wei_trends"] else {}
            )

            self.update_results()
            self.update_audit()
            self.update_plots()

            if c["export_csv"]:
                self.export_csvs()

            self.nb.select(self.result_tab)
            self.status.set("Simulation complete.")

        except Exception as e:
            self.status.set("Simulation failed.")
            messagebox.showerror(
                "Simulation Error",
                str(e) + "\n\n" + traceback.format_exc()
            )

    @staticmethod
    def _fmt(x, n=5):
        try:
            return f"{float(x):,.{n}f}"
        except Exception:
            return str(x)

    def update_results(self):
        r = self.nominal
        self.cards["W_system"].configure(text=self._fmt(r["W_system"], 3))
        self.cards["eta_sys"].configure(text=self._fmt(r["eta_sys"] * 100, 3))
        self.cards["Wnet"].configure(text=self._fmt(r["Wnet"], 3))
        self.cards["Q_evap"].configure(text=self._fmt(r["Q_evap"], 3))
        self.cards["m_wf"].configure(text=self._fmt(r["m_wf"], 6))
        self.cards["T_cond"].configure(text=self._fmt(r["T_cond"] - 273.15, 3))

        for item in self.tree.get_children():
            self.tree.delete(item)

        rows = [
            ("Working fluid", self.model.fluid, ""),
            ("Critical temperature", self.model.Tc, "K"),
            ("Exhaust inlet temperature", self.model.T_ex_in, "K"),
            ("Exhaust outlet temperature", r["T_ex_out"], "K"),
            ("Exhaust mass flow", self.model.m_dot_ex, "kg/s"),
            ("Evaporation temperature", self.model.T_evap, "K"),
            ("Evaporation pressure", self.model.P_evap, "kPa"),
            ("Evaporator heat input", r["Q_evap"], "kW"),
            ("Working-fluid mass flow", r["m_wf"], "kg/s"),
            ("Condenser temperature", r["T_cond"], "K"),
            ("Condenser pressure", r["P_cond"], "kPa"),
            ("Cooling-air outlet", r["T_air_out"], "K"),
            ("Condenser UA", r["UA_cond"], "kW/K"),
            ("Turbine power", r["Wt"], "kW"),
            ("Pump power", r["Wp"], "kW"),
            ("ORC net power", r["Wnet"], "kW"),
            ("Fan power", r["W_fan"], "kW"),
            ("System net power", r["W_system"], "kW"),
            ("ORC thermal efficiency", r["eta_th"] * 100, "%"),
            ("System efficiency", r["eta_sys"] * 100, "%"),
            ("Energy balance error", r["energy_error"], "kW"),
        ]
        for p, v, u in rows:
            self.tree.insert("", "end", values=(p, self._fmt(v, 8), u))

    def update_audit(self):
        r = self.nominal
        a = self.model.exergy_audit(r)
        checks = self.model.physical_checks(r)
        checks["Exergy balance closed"] = abs(a["exergy_residual"]) < 1e-5

        lines = [
            "PHYSICS / EXERGY AUDIT",
            "=" * 76,
            "",
            "PHYSICAL CHECKS",
            "-" * 76,
        ]
        lines += [
            f"{'PASS' if ok else 'FAIL':<6} {name}"
            for name, ok in checks.items()
        ]
        lines += [
            "",
            "EXERGY DESTRUCTION",
            "-" * 76,
            f"Pump                    : {a['I_pump']:.6f} kW",
            f"Evaporator              : {a['I_evap']:.6f} kW",
            f"Turbine                 : {a['I_turbine']:.6f} kW",
            f"Condenser               : {a['I_condenser']:.6f} kW",
            f"Total component I       : {a['I_total_components']:.6f} kW",
            "",
            "EXERGY PERFORMANCE",
            "-" * 76,
            f"Exhaust physical exergy : {a['Ex_exhaust']:.6f} kW",
            f"Air outlet exergy       : {a['Ex_air_out']:.6f} kW",
            f"ORC exergy efficiency   : {a['exergy_eff']*100:.6f} %",
            f"System exergy indicator : {a['system_exergy_eff']*100:.6f} %",
            f"Fan power               : {r['W_fan']:.6f} kW",
            f"Exergy residual         : {a['exergy_residual']:.6e} kW",
        ]

        if self.airflow_rows:
            valid = [x for x in self.airflow_rows if np.isfinite(x["W_system"])]
            if valid:
                best = max(valid, key=lambda x: x["W_system"])
                lines += [
                    "",
                    "AIRFLOW OPTIMUM",
                    "-" * 76,
                    f"Airflow                : {best['m_air']:.6f} kg/s",
                    f"System net power       : {best['W_system']:.6f} kW",
                    f"System efficiency      : {best['eta_sys']:.6f} %",
                ]

        self.audit.configure(state="normal")
        self.audit.delete("1.0", "end")
        self.audit.insert("1.0", "\n".join(lines))
        self.audit.configure(state="disabled")

    def update_plots(self):
        """Build a complete graphical dashboard from calculated results."""
        for frame in self.plot_pages.values():
            for w in frame.winfo_children():
                w.destroy()
        self.plot_canvases = {}

        try:
            import matplotlib
            matplotlib.use("TkAgg")
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
        except Exception as e:
            self.plot_label.configure(text=f"Matplotlib unavailable: {e}")
            return

        valid_air = [x for x in self.airflow_rows if np.isfinite(x["W_system"])]
        temp = self.trends.get("temperature", [])
        flow = self.trends.get("flow", [])
        amb = self.trends.get("ambient", [])
        r = self.nominal
        a = self.model.exergy_audit(r) if self.model and r else None

        def embed(fig, page_name):
            fig.tight_layout(pad=2.0)
            canvas = FigureCanvasTkAgg(fig, master=self.plot_pages[page_name])
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)
            self.plot_canvases[page_name] = canvas

        def style_axes(ax, title=None, xlabel=None, ylabel=None):
            if title: ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
            if xlabel: ax.set_xlabel(xlabel)
            if ylabel: ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.25)

        # ------------------------------------------------------------
        # 1. OVERVIEW — process schematic + key performance numbers
        # ------------------------------------------------------------
        fig = Figure(figsize=(12, 7.2), dpi=100)
        ax = fig.add_subplot(111)
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 8)
        ax.axis("off")
        ax.set_title("HFC-245fa Organic Rankine Cycle — Graphical System Overview",
                     fontsize=15, fontweight="bold", pad=14)

        boxes = [
            (0.7, 4.8, 2.1, 1.35, "GAS-TURBINE\nEXHAUST", f"{self.model.T_ex_in:.0f} K\n{self.model.m_dot_ex:.2f} kg/s"),
            (3.3, 4.8, 2.1, 1.35, "EVAPORATOR", f"Q = {r['Q_evap']:.1f} kW\nUA = {getattr(self.model, 'UA_evap', np.nan):.3f} kW/K"),
            (5.9, 4.8, 2.1, 1.35, "TURBINE", f"Wt = {r['Wt']:.1f} kW\nηt = {self.model.eta_t:.2f}"),
            (8.5, 4.8, 2.1, 1.35, "CONDENSER", f"{r['T_cond']-273.15:.2f} °C\n{r['m_air']:.1f} kg/s air"),
            (5.9, 1.7, 2.1, 1.35, "PUMP", f"Wp = {r['Wp']:.1f} kW\nηp = {self.model.eta_p:.2f}"),
        ]
        for x, y, w, h, title, sub in boxes:
            patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                   linewidth=1.5, fill=False)
            ax.add_patch(patch)
            ax.text(x+w/2, y+h*0.63, title, ha="center", va="center",
                    fontsize=10, fontweight="bold")
            ax.text(x+w/2, y+h*0.28, sub, ha="center", va="center", fontsize=9)

        arrows = [
            ((2.8, 5.48), (3.3, 5.48)),
            ((5.4, 5.48), (5.9, 5.48)),
            ((8.0, 5.48), (8.5, 5.48)),
            ((9.55, 4.8), (9.55, 3.45)),
            ((8.5, 2.38), (8.0, 2.38)),
            ((5.9, 2.38), (4.8, 2.38)),
            ((4.8, 2.38), (4.8, 4.8)),
        ]
        for p1, p2 in arrows:
            ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="->", mutation_scale=15,
                                         linewidth=1.4))

        ax.text(10.8, 5.48, f"Air out\n{r['T_air_out']-273.15:.1f} °C",
                ha="center", va="center", fontsize=9)
        ax.text(6.95, 0.55,
                f"SYSTEM NET POWER  {r['W_system']:.2f} kW     |     SYSTEM EFFICIENCY  {r['eta_sys']*100:.3f}%     |     FAN  {r['W_fan']:.2f} kW",
                ha="center", va="center", fontsize=11, fontweight="bold")
        embed(fig, "Overview")

        # ------------------------------------------------------------
        # 2. AIRFLOW — four engineering plots
        # ------------------------------------------------------------
        if valid_air:
            x = np.array([q["m_air"] for q in valid_air])
            p = np.array([q["W_system"] for q in valid_air])
            eta = np.array([q["eta_sys"] for q in valid_air])
            tc = np.array([q["T_cond"] - 273.15 for q in valid_air])
            fan = np.array([q["W_fan"] for q in valid_air])
            best = valid_air[int(np.nanargmax(p))]

            fig = Figure(figsize=(12, 7.2), dpi=100)
            axes = [fig.add_subplot(221), fig.add_subplot(222),
                    fig.add_subplot(223), fig.add_subplot(224)]
            axes[0].plot(x, p, marker="o")
            axes[0].axvline(best["m_air"], linestyle="--", alpha=0.5)
            style_axes(axes[0], "System Net Power vs Cooling Airflow", "Air flow (kg/s)", "Net power (kW)")
            axes[0].annotate(f"Optimum\n{best['m_air']:.1f} kg/s", (best["m_air"], best["W_system"]),
                             xytext=(8, 8), textcoords="offset points")

            axes[1].plot(x, eta, marker="o")
            style_axes(axes[1], "System Efficiency vs Cooling Airflow", "Air flow (kg/s)", "Efficiency (%)")

            axes[2].plot(x, tc, marker="o")
            style_axes(axes[2], "Condenser Temperature vs Cooling Airflow", "Air flow (kg/s)", "Condenser T (°C)")

            axes[3].plot(x, fan, marker="o")
            style_axes(axes[3], "Fan Parasitic Power vs Cooling Airflow", "Air flow (kg/s)", "Fan power (kW)")
            embed(fig, "Airflow")
        else:
            ttk.Label(self.plot_pages["Airflow"], text="Enable the cooling-airflow study to generate these plots.", font=("Segoe UI", 12)).pack(pady=30)

        # ------------------------------------------------------------
        # 3. HEAT SOURCE — exhaust temperature + exhaust flow
        # ------------------------------------------------------------
        if temp or flow:
            fig = Figure(figsize=(12, 7.2), dpi=100)
            axes = [fig.add_subplot(221), fig.add_subplot(222),
                    fig.add_subplot(223), fig.add_subplot(224)]
            if temp:
                xt = np.array([q["T_ex_in"] for q in temp])
                pt = np.array([q["Wsystem"] for q in temp])
                et = np.array([q["eta_sys"] for q in temp])
                axes[0].plot(xt, pt, marker="o")
                style_axes(axes[0], "Net Power vs Exhaust Inlet Temperature", "Exhaust T (K)", "Net power (kW)")
                axes[1].plot(xt, et, marker="o")
                style_axes(axes[1], "Efficiency vs Exhaust Inlet Temperature", "Exhaust T (K)", "Efficiency (%)")
            else:
                for ax in axes[:2]: ax.axis("off")

            if flow:
                xf = np.array([q["m_ex"] for q in flow])
                pf = np.array([q["Wsystem"] for q in flow])
                ef = np.array([q["eta_sys"] for q in flow])
                axes[2].plot(xf, pf, marker="o")
                style_axes(axes[2], "Net Power vs Exhaust Mass Flow", "Exhaust flow (kg/s)", "Net power (kW)")
                axes[3].plot(xf, ef, marker="o")
                style_axes(axes[3], "Efficiency vs Exhaust Mass Flow", "Exhaust flow (kg/s)", "Efficiency (%)")
            else:
                for ax in axes[2:]: ax.axis("off")
            embed(fig, "Heat Source")
        else:
            ttk.Label(self.plot_pages["Heat Source"], text="Enable literature/reference trend checks to generate heat-source plots.", font=("Segoe UI", 12)).pack(pady=30)

        # ------------------------------------------------------------
        # 4. AMBIENT — condenser response to ambient conditions
        # ------------------------------------------------------------
        if amb:
            xa = np.array([q["T_ambient_C"] for q in amb])
            pa = np.array([q["Wsystem"] for q in amb])
            ea = np.array([q["eta_sys"] for q in amb])
            ca = np.array([q["Tcond_C"] for q in amb])
            fig = Figure(figsize=(12, 7.2), dpi=100)
            axes = [fig.add_subplot(221), fig.add_subplot(222),
                    fig.add_subplot(223), fig.add_subplot(224)]
            axes[0].plot(xa, pa, marker="o")
            style_axes(axes[0], "Net Power vs Ambient Temperature", "Ambient T (°C)", "Net power (kW)")
            axes[1].plot(xa, ea, marker="o")
            style_axes(axes[1], "Efficiency vs Ambient Temperature", "Ambient T (°C)", "Efficiency (%)")
            axes[2].plot(xa, ca, marker="o")
            style_axes(axes[2], "Condenser Temperature vs Ambient Temperature", "Ambient T (°C)", "Condenser T (°C)")
            axes[3].plot(xa, ca - xa, marker="o")
            style_axes(axes[3], "Condenser-to-Ambient Temperature Lift", "Ambient T (°C)", "Tcond − Tamb (°C)")
            embed(fig, "Ambient")
        else:
            ttk.Label(self.plot_pages["Ambient"], text="Enable literature/reference trend checks to generate ambient plots.", font=("Segoe UI", 12)).pack(pady=30)

        # ------------------------------------------------------------
        # 5. EXERGY — component destruction + performance
        # ------------------------------------------------------------
        if a:
            fig = Figure(figsize=(12, 7.2), dpi=100)
            ax1 = fig.add_subplot(221)
            names = ["Pump", "Evaporator", "Turbine", "Condenser"]
            vals = [a["I_pump"], a["I_evap"], a["I_turbine"], a["I_condenser"]]
            ax1.bar(names, vals)
            style_axes(ax1, "Component Exergy Destruction", None, "Exergy destruction (kW)")
            ax1.tick_params(axis="x", rotation=20)

            ax2 = fig.add_subplot(222)
            ax2.bar(["ORC", "System"], [a["exergy_eff"]*100, a["system_exergy_eff"]*100])
            style_axes(ax2, "Exergy Efficiency", None, "Exergy efficiency (%)")

            ax3 = fig.add_subplot(223)
            ax3.bar(["Exhaust\nphysical exergy", "Air outlet\nexergy", "Useful ORC\nnet work"],
                    [a["Ex_exhaust"], a["Ex_air_out"], r["Wnet"]])
            style_axes(ax3, "Exergy Flow Indicators", None, "Power / exergy rate (kW)")

            ax4 = fig.add_subplot(224)
            ax4.bar(["Evaporator", "Condenser", "Turbine", "Pump"], vals)
            style_axes(ax4, "Irreversibility Distribution", None, "I (kW)")
            ax4.tick_params(axis="x", rotation=20)
            embed(fig, "Exergy")

        # ------------------------------------------------------------
        # 6. CYCLE STATES — thermodynamic state map
        # ------------------------------------------------------------
        fig = Figure(figsize=(12, 7.2), dpi=100)
        ax = fig.add_subplot(111)
        ax.set_title("R245fa Cycle State Map", fontsize=15, fontweight="bold", pad=14)
        ax.set_xlabel("Specific entropy, s (kJ/kg·K)")
        ax.set_ylabel("Specific enthalpy, h (kJ/kg)")
        try:
            s_vals = np.array([r["s1"], r["s2"], self.model.s3, r["s4a"], r["s1"]])
            h_vals = np.array([r["h1"], r["h2"], self.model.h3, r["h4a"], r["h1"]])
            ax.plot(s_vals, h_vals, marker="o")
            labels = ["1 Pump inlet", "2 Pump outlet", "3 Turbine inlet", "4 Turbine outlet", "1"]
            for sx, hy, lab in zip(s_vals[:-1], h_vals[:-1], labels[:-1]):
                ax.annotate(lab, (sx, hy), xytext=(7, 7), textcoords="offset points", fontsize=9)
            style_axes(ax, None, "Specific entropy, s (kJ/kg·K)", "Specific enthalpy, h (kJ/kg)")
            ax.text(0.02, 0.97,
                    f"T_evap = {self.model.T_evap:.2f} K   |   T_cond = {r['T_cond']:.2f} K   |   P_evap = {self.model.P_evap:.1f} kPa   |   P_cond = {r['P_cond']:.1f} kPa",
                    transform=ax.transAxes, va="top", fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.35", fill=False))
        except Exception as e:
            ax.text(0.5, 0.5, f"Cycle-state plot unavailable:\n{e}", ha="center", va="center")
        embed(fig, "Cycle States")

        self.plot_label.configure(
            text=(
                "Graphical analysis ready  •  Overview | Airflow | Heat Source | Ambient | Exergy | Cycle States"
            )
        )

    def export_csvs(self):
        folder = Path.cwd() / "ORC_GUI_Results"
        folder.mkdir(exist_ok=True)

        if self.airflow_rows:
            self._write_csv(folder / "orc_airflow_results.csv", self.airflow_rows)

        for name, rows in self.trends.items():
            if rows:
                self._write_csv(folder / f"orc_{name}_trend.csv", rows)

    @staticmethod
    def _write_csv(path, rows):
        with Path(path).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    def save_nominal(self):
        if self.nominal is None:
            messagebox.showinfo("No results", "Run a simulation first.")
            return

        path = filedialog.asksaveasfilename(
            title="Save nominal results",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")]
        )
        if not path:
            return

        rows = [
            {"parameter": k, "value": v}
            for k, v in self.nominal.items()
            if isinstance(v, (int, float, np.number))
        ]
        self._write_csv(path, rows)
        messagebox.showinfo("Saved", f"Saved to:\n{path}")

    def clear(self):
        self.nominal = None
        self.model = None
        self.airflow_rows = []
        self.trends = {}

        for x in self.cards.values():
            x.configure(text="—")
        for item in self.tree.get_children():
            self.tree.delete(item)

        self.audit.configure(state="normal")
        self.audit.delete("1.0", "end")
        self.audit.configure(state="disabled")

        for w in self.plot_frame.winfo_children():
            w.destroy()
        self.plot_label.configure(text="Run an airflow study to generate plots.")
        self.status.set("Results cleared.")


if __name__ == "__main__":
    app = ORCGUI()
    app.mainloop()
