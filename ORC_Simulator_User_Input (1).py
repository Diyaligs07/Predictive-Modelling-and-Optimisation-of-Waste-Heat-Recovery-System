
"""
USER-INPUT ORC SIMULATOR — HFC-245fa / R245fa
================================================

A general-purpose version of the validated ORC model.

IMPORTANT MODELING PRINCIPLE
-----------------------------
The user enters operating/design assumptions and model parameters.
Thermodynamic state properties (P, h, s, quality, etc.) are calculated
from CoolProp and are NOT manually entered. This keeps the cycle
thermodynamically consistent.

Model structure
---------------
USER INPUT
    ↓
INPUT VALIDATION
    ↓
COOLPROP PROPERTY ENGINE
    ↓
FINITE-UA EVAPORATOR
    ↓
PUMP + TURBINE
    ↓
COUPLED AIR-COOLED CONDENSER
    ↓
FAN PARASITIC POWER
    ↓
ENERGY / PERFORMANCE ANALYSIS
    ↓
OPTIONAL CALIBRATION / PARAMETRIC STUDIES / OPTIMIZATION
    ↓
EXERGY AUDIT + PHYSICAL CHECKS

Dependencies
------------
pip install numpy scipy CoolProp

This program is based on the corrected model developed for the
HFC-245fa gas-turbine-exhaust ORC study. Values that are not supplied
by a user are only defaults; they are not automatically claimed to be
reported literature data.
"""

import math
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, least_squares
from CoolProp.CoolProp import PropsSI


# ============================================================
# 1. INPUT HELPERS
# ============================================================

def ask(prompt, default, cast=float):
    """Ask for a value; pressing Enter keeps the displayed default."""
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if raw == "":
            return default
        try:
            return cast(raw)
        except ValueError:
            print("Invalid input. Please enter a valid value.")


def ask_text(prompt, default):
    raw = input(f"{prompt} [{default}]: ").strip()
    return raw if raw else default


def ask_bool(prompt, default=True):
    suffix = "Y/n" if default else "y/N"
    while True:
        raw = input(f"{prompt} ({suffix}): ").strip().lower()
        if raw == "":
            return default
        if raw in ("y", "yes", "1", "true"):
            return True
        if raw in ("n", "no", "0", "false"):
            return False
        print("Please enter y or n.")


def ask_choice(prompt, choices, default):
    choices_text = "/".join(choices)
    while True:
        raw = input(f"{prompt} [{choices_text}; default={default}]: ").strip()
        if raw == "":
            return default
        if raw in choices:
            return raw
        print(f"Choose one of: {choices_text}")


def ask_float_list(prompt, default):
    raw = input(f"{prompt} [{default}]: ").strip()
    if raw == "":
        return np.array(default, dtype=float)
    try:
        values = [float(x.strip()) for x in raw.split(",") if x.strip()]
        if not values:
            raise ValueError
        return np.array(values, dtype=float)
    except ValueError:
        print("Invalid list. Using default.")
        return np.array(default, dtype=float)


# ============================================================
# 2. USER INPUT CONFIGURATION
# ============================================================

def get_user_config():
    print("\n" + "=" * 82)
    print("USER-INPUT ORC SIMULATOR — CONFIGURATION")
    print("=" * 82)
    print("Press Enter to accept the displayed default.")
    print("Use SI units unless explicitly stated otherwise.")
    print()

    fluid = ask_text("Working fluid", "R245fa")

    print("\n--- HEAT SOURCE / GAS-TURBINE EXHAUST ---")
    T_ex_in = ask(
        "Exhaust inlet temperature (K)",
        650.0,
    )
    m_dot_ex = ask(
        "Exhaust mass flow rate (kg/s)",
        5.7,
    )
    cp_ex = ask(
        "Exhaust specific heat, assumed constant (kJ/kg-K)",
        1.07,
    )

    print("\n--- ORC DESIGN ---")
    T_evap = ask(
        "Evaporation / saturation temperature (K)",
        400.0,
    )
    eta_t = ask(
        "Turbine isentropic efficiency (0-1)",
        0.80,
    )
    eta_p = ask(
        "Pump isentropic efficiency (0-1)",
        0.75,
    )

    print("\n--- COOLING AIR / CONDENSER ---")
    T_ambient = ask(
        "Cooling-air inlet / ambient temperature (K)",
        279.15,
    )
    cp_air = ask(
        "Cooling-air specific heat, assumed constant (kJ/kg-K)",
        1.005,
    )
    m_air_ref = ask(
        "Reference cooling-air mass flow (kg/s)",
        37.5,
    )
    UA_cond_ref = ask(
        "Reference condenser UA (kW/K)",
        25.0,
    )
    n_UA = ask(
        "Condenser UA airflow exponent",
        0.80,
    )

    print("\n--- EVAPORATOR ---")
    UA_evap = ask(
        "Evaporator UA (kW/K)",
        5.0,
    )

    print("\n--- FAN MODEL ---")
    W_fan_ref = ask(
        "Fan power at reference airflow (kW)",
        5.0,
    )
    fan_exponent = ask(
        "Fan-power airflow exponent",
        3.0,
    )

    print("\n--- REFERENCE / CALIBRATION TARGETS ---")
    W_net_target = ask(
        "Target system net power for calibration (kW)",
        100.0,
    )
    eta_sys_target = ask(
        "Target system efficiency for calibration (fraction)",
        0.097,
    )
    run_calibration = ask_bool(
        "Calibrate evaporator/condenser UA to the two target values?",
        True,
    )

    print("\n--- EXERGY REFERENCE ---")
    use_ambient_as_dead_state = ask_bool(
        "Use cooling-air inlet temperature as dead-state T0?",
        True,
    )
    if use_ambient_as_dead_state:
        T0 = T_ambient
    else:
        T0 = ask("Dead-state temperature T0 (K)", 279.15)

    print("\n--- STUDIES ---")
    run_airflow_study = ask_bool(
        "Run cooling-airflow study?",
        True,
    )

    if run_airflow_study:
        airflow_values = ask_float_list(
            "Airflow values, comma-separated (kg/s)",
            [18, 20, 25, 30, 35, 37.5, 40, 45, 50, 60, 70, 80, 95],
        )
    else:
        airflow_values = np.array([m_air_ref], dtype=float)

    run_wei_trends = ask_bool(
        "Run literature/reference trend checks?",
        True,
    )

    if run_wei_trends:
        print("\nEnter the comparison points used for your reference source.")
        exhaust_temperature_points = ask_float_list(
            "Exhaust inlet temperatures (K)",
            [610, 620, 630, 640, 650],
        )
        exhaust_flow_points = ask_float_list(
            "Exhaust mass flows (kg/s)",
            [4.4, 4.8, 5.2, 5.7, 6.0],
        )
        ambient_points_C = ask_float_list(
            "Ambient temperatures (degC)",
            [6, 15, 25, 35, 45, 67],
        )
    else:
        exhaust_temperature_points = np.array([], dtype=float)
        exhaust_flow_points = np.array([], dtype=float)
        ambient_points_C = np.array([], dtype=float)

    run_exergy = ask_bool(
        "Run exergy analysis and physical consistency audit?",
        True,
    )

    export_csv = ask_bool(
        "Export airflow/study results to CSV files?",
        True,
    )

    return {
        "fluid": fluid,
        "T_ex_in": T_ex_in,
        "m_dot_ex": m_dot_ex,
        "cp_ex": cp_ex,
        "T_evap": T_evap,
        "eta_t": eta_t,
        "eta_p": eta_p,
        "T_ambient": T_ambient,
        "cp_air": cp_air,
        "m_air_ref": m_air_ref,
        "UA_cond_ref": UA_cond_ref,
        "n_UA": n_UA,
        "UA_evap": UA_evap,
        "W_fan_ref": W_fan_ref,
        "fan_exponent": fan_exponent,
        "W_net_target": W_net_target,
        "eta_sys_target": eta_sys_target,
        "run_calibration": run_calibration,
        "T0": T0,
        "run_airflow_study": run_airflow_study,
        "airflow_values": airflow_values,
        "run_wei_trends": run_wei_trends,
        "exhaust_temperature_points": exhaust_temperature_points,
        "exhaust_flow_points": exhaust_flow_points,
        "ambient_points_C": ambient_points_C,
        "run_exergy": run_exergy,
        "export_csv": export_csv,
    }


# ============================================================
# 3. INPUT VALIDATION
# ============================================================

def validate_config(c):
    errors = []

    if not c["fluid"]:
        errors.append("Working fluid cannot be empty.")

    if c["T_ex_in"] <= 0:
        errors.append("Exhaust inlet temperature must be > 0 K.")
    if c["m_dot_ex"] <= 0:
        errors.append("Exhaust mass flow must be > 0 kg/s.")
    if c["cp_ex"] <= 0:
        errors.append("Exhaust cp must be > 0.")

    if c["T_ambient"] <= 0:
        errors.append("Ambient temperature must be > 0 K.")
    if c["cp_air"] <= 0:
        errors.append("Air cp must be > 0.")
    if c["m_air_ref"] <= 0:
        errors.append("Reference air flow must be > 0.")
    if c["UA_evap"] <= 0:
        errors.append("Evaporator UA must be > 0.")
    if c["UA_cond_ref"] <= 0:
        errors.append("Condenser UA must be > 0.")

    if not (0 < c["eta_t"] <= 1):
        errors.append("Turbine efficiency must be between 0 and 1.")
    if not (0 < c["eta_p"] <= 1):
        errors.append("Pump efficiency must be between 0 and 1.")

    if c["W_fan_ref"] < 0:
        errors.append("Reference fan power cannot be negative.")
    if c["fan_exponent"] < 0:
        errors.append("Fan exponent cannot be negative.")
    if c["n_UA"] < 0:
        errors.append("UA airflow exponent cannot be negative.")

    if c["T0"] <= 0:
        errors.append("Dead-state temperature T0 must be > 0 K.")

    if np.any(c["airflow_values"] <= 0):
        errors.append("All airflow-study values must be > 0.")

    if c["W_net_target"] <= 0:
        errors.append("Calibration target power must be > 0.")
    if not (0 < c["eta_sys_target"] < 1):
        errors.append("Calibration target efficiency must be between 0 and 1.")

    try:
        Tc = PropsSI("Tcrit", c["fluid"])
    except Exception as exc:
        errors.append(f"CoolProp could not load fluid '{c['fluid']}': {exc}")
        return errors

    if c["T_evap"] >= Tc:
        errors.append(
            f"Evaporation temperature must be below the critical temperature "
            f"of {c['fluid']} ({Tc:.3f} K)."
        )

    if c["T_evap"] >= c["T_ex_in"]:
        errors.append("Evaporation temperature must be below exhaust inlet temperature.")

    if c["T_ambient"] >= c["T_evap"]:
        errors.append("Ambient temperature must be below evaporation temperature.")

    return errors


# ============================================================
# 4. MODEL CLASS
# ============================================================

class ORCModel:
    def __init__(self, config):
        self.c = config
        self.fluid = config["fluid"]

        self.T_ex_in = config["T_ex_in"]
        self.m_dot_ex = config["m_dot_ex"]
        self.cp_ex = config["cp_ex"]

        self.T_evap = config["T_evap"]
        self.eta_t = config["eta_t"]
        self.eta_p = config["eta_p"]

        self.T_ambient = config["T_ambient"]
        self.cp_air = config["cp_air"]
        self.m_air_ref = config["m_air_ref"]
        self.UA_cond_ref = config["UA_cond_ref"]
        self.n_UA = config["n_UA"]

        self.UA_evap = config["UA_evap"]

        self.W_fan_ref = config["W_fan_ref"]
        self.fan_exponent = config["fan_exponent"]

        self.T0 = config["T0"]

        self.W_net_target = config["W_net_target"]
        self.eta_sys_target = config["eta_sys_target"]

        self.Tc = PropsSI("Tcrit", self.fluid)

        # State 3 is fixed by the chosen evaporation temperature.
        self.P_evap = (
            PropsSI("P", "T", self.T_evap, "Q", 1, self.fluid) / 1000.0
        )
        self.h3 = PropsSI(
            "H", "T", self.T_evap, "Q", 1, self.fluid
        ) / 1000.0
        self.s3 = PropsSI(
            "S", "T", self.T_evap, "Q", 1, self.fluid
        ) / 1000.0

    # --------------------------------------------------------
    # Property helpers
    # --------------------------------------------------------

    def h_PT(self, P_kPa, T_K):
        return PropsSI(
            "H", "P", P_kPa * 1000.0, "T", T_K, self.fluid
        ) / 1000.0

    def s_PT(self, P_kPa, T_K):
        return PropsSI(
            "S", "P", P_kPa * 1000.0, "T", T_K, self.fluid
        ) / 1000.0

    @staticmethod
    def lmtd(dt1, dt2):
        if dt1 <= 0 or dt2 <= 0:
            raise ValueError("LMTD terminal differences must be positive.")
        if abs(dt1 - dt2) < 1e-12:
            return dt1
        return (dt1 - dt2) / math.log(dt1 / dt2)

    # --------------------------------------------------------
    # Evaporator
    # --------------------------------------------------------

    def evaporator_model(self, UA_value=None):
        UA_value = self.UA_evap if UA_value is None else UA_value

        if UA_value <= 0:
            raise ValueError("Evaporator UA must be positive.")

        dt1 = self.T_ex_in - self.T_evap
        if dt1 <= 0:
            raise ValueError("Exhaust inlet temperature must exceed T_evap.")

        def residual(T_ex_out):
            dt2 = T_ex_out - self.T_evap
            if dt2 <= 0 or dt2 >= dt1:
                return np.nan

            q_hx = UA_value * self.lmtd(dt1, dt2)
            q_ex = self.m_dot_ex * self.cp_ex * (
                self.T_ex_in - T_ex_out
            )
            return q_hx - q_ex

        T_low = self.T_evap + 1e-7
        T_high = self.T_ex_in - 1e-7

        T_ex_out = brentq(
            residual,
            T_low,
            T_high,
            xtol=1e-9,
        )

        Q_evap = self.m_dot_ex * self.cp_ex * (
            self.T_ex_in - T_ex_out
        )

        return {
            "T_ex_out": T_ex_out,
            "Q_evap": Q_evap,
            "LMTD_evap": self.lmtd(
                dt1, T_ex_out - self.T_evap
            ),
            "UA_evap": UA_value,
        }

    # --------------------------------------------------------
    # ORC cycle at a specified condenser temperature
    # --------------------------------------------------------

    def cycle_at_Tcond(self, T_cond, Q_evap, validate=True):
        if not (self.T_ambient < T_cond < self.T_evap):
            return None

        if Q_evap <= 0:
            return None

        # State 1: saturated liquid leaving condenser.
        P_cond = (
            PropsSI("P", "T", T_cond, "Q", 0, self.fluid) / 1000.0
        )
        h1 = (
            PropsSI("H", "T", T_cond, "Q", 0, self.fluid) / 1000.0
        )
        s1 = (
            PropsSI("S", "T", T_cond, "Q", 0, self.fluid) / 1000.0
        )

        # Pump 1 -> 2.
        h2s = (
            PropsSI(
                "H",
                "P",
                self.P_evap * 1000.0,
                "S",
                s1 * 1000.0,
                self.fluid,
            ) / 1000.0
        )

        wp_ideal = h2s - h1
        wp = wp_ideal / self.eta_p
        h2 = h1 + wp

        T2 = PropsSI(
            "T",
            "P",
            self.P_evap * 1000.0,
            "H",
            h2 * 1000.0,
            self.fluid,
        )

        s2 = (
            PropsSI(
                "S",
                "P",
                self.P_evap * 1000.0,
                "H",
                h2 * 1000.0,
                self.fluid,
            ) / 1000.0
        )

        q_evap = self.h3 - h2

        if q_evap <= 0:
            return None

        # Working-fluid flow from the actual evaporator duty.
        m_wf = Q_evap / q_evap

        # Turbine 3 -> 4.
        h4s = (
            PropsSI(
                "H",
                "P",
                P_cond * 1000.0,
                "S",
                self.s3 * 1000.0,
                self.fluid,
            ) / 1000.0
        )

        wt_ideal = self.h3 - h4s
        wt = self.eta_t * wt_ideal
        h4a = self.h3 - wt

        if h4a <= h1:
            return None

        T4a = PropsSI(
            "T",
            "P",
            P_cond * 1000.0,
            "H",
            h4a * 1000.0,
            self.fluid,
        )

        s4a = (
            PropsSI(
                "S",
                "P",
                P_cond * 1000.0,
                "H",
                h4a * 1000.0,
                self.fluid,
            ) / 1000.0
        )

        Wp = m_wf * wp
        Wt = m_wf * wt
        Wnet = Wt - Wp

        q_cond = h4a - h1
        Q_cond = m_wf * q_cond

        energy_error = (
            Q_evap + Wp - Q_cond - Wt
        )

        if validate and abs(energy_error) > max(
            1e-5,
            1e-7 * Q_evap,
        ):
            raise RuntimeError(
                f"ORC energy balance failed: {energy_error:.6e} kW"
            )

        eta_th = Wnet / Q_evap

        return {
            "T_cond": T_cond,
            "P_cond": P_cond,
            "h1": h1,
            "s1": s1,
            "h2s": h2s,
            "h2": h2,
            "s2": s2,
            "T2": T2,
            "wp_ideal": wp_ideal,
            "wp": wp,
            "q_evap": q_evap,
            "m_wf": m_wf,
            "h4s": h4s,
            "h4a": h4a,
            "T4a": T4a,
            "s4a": s4a,
            "wt_ideal": wt_ideal,
            "wt": wt,
            "Wt": Wt,
            "Wp": Wp,
            "Wnet": Wnet,
            "q_cond": q_cond,
            "Q_cond": Q_cond,
            "eta_th": eta_th,
            "energy_error": energy_error,
        }

    # --------------------------------------------------------
    # Condenser
    # --------------------------------------------------------

    def condenser_result(
        self,
        T_cond,
        m_air,
        Q_evap,
        UA_cond_ref_value=None,
    ):
        if UA_cond_ref_value is None:
            UA_cond_ref_value = self.UA_cond_ref

        cycle = self.cycle_at_Tcond(
            T_cond,
            Q_evap,
        )

        if cycle is None or m_air <= 0:
            return None

        T_air_out = (
            self.T_ambient
            + cycle["Q_cond"] / (m_air * self.cp_air)
        )

        # The cooling air must leave warmer than it entered but cooler
        # than the condensing refrigerant.
        if (
            T_air_out <= self.T_ambient
            or T_air_out >= T_cond
        ):
            return None

        dt1 = T_cond - self.T_ambient
        dt2 = T_cond - T_air_out

        if dt1 <= 0 or dt2 <= 0:
            return None

        LMTD = self.lmtd(dt1, dt2)

        UA = (
            UA_cond_ref_value
            * (m_air / self.m_air_ref) ** self.n_UA
        )

        Q_HX = UA * LMTD
        residual = Q_HX - cycle["Q_cond"]

        return {
            **cycle,
            "m_air": m_air,
            "T_air_in": self.T_ambient,
            "T_air_out": T_air_out,
            "DeltaT1_cond": dt1,
            "DeltaT2_cond": dt2,
            "LMTD_cond": LMTD,
            "UA_cond": UA,
            "Q_HX": Q_HX,
            "condenser_residual": residual,
        }

    def solve_condenser(
        self,
        m_air,
        Q_evap,
        UA_cond_ref_value=None,
    ):
        T_low = self.T_ambient + 0.05
        T_high = self.T_evap - 0.05

        if T_low >= T_high:
            return None

        grid = np.linspace(T_low, T_high, 140)
        valid = []

        for T in grid:
            try:
                r = self.condenser_result(
                    T,
                    m_air,
                    Q_evap,
                    UA_cond_ref_value,
                )
                if (
                    r is not None
                    and np.isfinite(r["condenser_residual"])
                ):
                    valid.append(
                        (T, r["condenser_residual"])
                    )
            except Exception:
                continue

        for (T1, f1), (T2, f2) in zip(
            valid[:-1],
            valid[1:],
        ):
            if f1 == 0:
                return self.condenser_result(
                    T1,
                    m_air,
                    Q_evap,
                    UA_cond_ref_value,
                )

            if f1 * f2 < 0:
                root = brentq(
                    lambda T: self.condenser_result(
                        T,
                        m_air,
                        Q_evap,
                        UA_cond_ref_value,
                    )["condenser_residual"],
                    T1,
                    T2,
                    xtol=1e-8,
                )

                return self.condenser_result(
                    root,
                    m_air,
                    Q_evap,
                    UA_cond_ref_value,
                )

        return None

    # --------------------------------------------------------
    # Fan
    # --------------------------------------------------------

    def fan_power(self, m_air):
        if m_air <= 0:
            return np.nan

        return (
            self.W_fan_ref
            * (m_air / self.m_air_ref) ** self.fan_exponent
        )

    # --------------------------------------------------------
    # Complete operating point
    # --------------------------------------------------------

    def operating_point(
        self,
        m_air,
        UA_evap_value=None,
        UA_cond_ref_value=None,
    ):
        if UA_evap_value is None:
            UA_evap_value = self.UA_evap
        if UA_cond_ref_value is None:
            UA_cond_ref_value = self.UA_cond_ref

        evap = self.evaporator_model(
            UA_evap_value
        )

        cond = self.solve_condenser(
            m_air,
            evap["Q_evap"],
            UA_cond_ref_value,
        )

        if cond is None:
            return None

        Wfan = self.fan_power(m_air)
        Wsystem = cond["Wnet"] - Wfan

        Q_exhaust = evap["Q_evap"]

        eta_sys = (
            Wsystem / Q_exhaust
            if Q_exhaust > 0
            else np.nan
        )

        Ex_exhaust = (
            self.m_dot_ex
            * self.cp_ex
            * (
                (self.T_ex_in - evap["T_ex_out"])
                - self.T0
                * math.log(
                    self.T_ex_in
                    / evap["T_ex_out"]
                )
            )
        )

        ex_eff = (
            Wsystem / Ex_exhaust
            if Ex_exhaust > 0
            else np.nan
        )

        return {
            **evap,
            **cond,
            "W_fan": Wfan,
            "W_system": Wsystem,
            "eta_sys": eta_sys,
            "Q_exhaust": Q_exhaust,
            "Ex_exhaust": Ex_exhaust,
            "ex_eff": ex_eff,
        }

    # --------------------------------------------------------
    # Exergy audit
    # --------------------------------------------------------

    def exergy_audit(self, r):
        T0 = self.T0

        ds_exhaust = (
            self.cp_ex
            * math.log(
                r["T_ex_out"] / self.T_ex_in
            )
        )

        ds_air = (
            self.cp_air
            * math.log(
                r["T_air_out"] / T0
            )
        )

        I_pump = (
            r["m_wf"]
            * T0
            * (r["s2"] - r["s1"])
        )

        I_evap = T0 * (
            r["m_wf"]
            * (self.s3 - r["s2"])
            + self.m_dot_ex
            * ds_exhaust
        )

        I_turbine = (
            r["m_wf"]
            * T0
            * (r["s4a"] - self.s3)
        )

        I_condenser = T0 * (
            r["m_wf"]
            * (r["s1"] - r["s4a"])
            + r["m_air"]
            * ds_air
        )

        I_total = (
            I_pump
            + I_evap
            + I_turbine
            + I_condenser
        )

        Ex_exhaust = r["Ex_exhaust"]

        Ex_air_out = (
            r["m_air"]
            * self.cp_air
            * (
                (r["T_air_out"] - T0)
                - T0
                * math.log(
                    r["T_air_out"] / T0
                )
            )
        )

        residual = Ex_exhaust - (
            r["Wnet"]
            + Ex_air_out
            + I_total
        )

        exergy_eff = (
            r["Wnet"] / Ex_exhaust
            if Ex_exhaust > 0
            else np.nan
        )

        system_exergy_eff = (
            r["W_system"] / Ex_exhaust
            if Ex_exhaust > 0
            else np.nan
        )

        return {
            "I_pump": I_pump,
            "I_evap": I_evap,
            "I_turbine": I_turbine,
            "I_condenser": I_condenser,
            "I_total_components": I_total,
            "Ex_exhaust": Ex_exhaust,
            "Ex_air_out": Ex_air_out,
            "exergy_eff": exergy_eff,
            "system_exergy_eff": system_exergy_eff,
            "exergy_residual": residual,
            "ds_exhaust": ds_exhaust,
            "ds_air": ds_air,
        }

    # --------------------------------------------------------
    # Physical checks
    # --------------------------------------------------------

    def physical_checks(self, r):
        checks = {
            "T_cond > T_ambient":
                r["T_cond"] > self.T_ambient,

            "T_cond < T_evap":
                r["T_cond"] < self.T_evap,

            "T_evap < T_critical":
                self.T_evap < self.Tc,

            "T_air_out > T_air_in":
                r["T_air_out"] > self.T_ambient,

            "T_air_out < T_cond":
                r["T_air_out"] < r["T_cond"],

            "T_ex_out < T_ex_in":
                r["T_ex_out"] < self.T_ex_in,

            "Q_evap > 0":
                r["Q_evap"] > 0,

            "Q_cond > 0":
                r["Q_cond"] > 0,

            "Wt > 0":
                r["Wt"] > 0,

            "Wsystem finite":
                np.isfinite(r["W_system"]),

            "ORC energy balance closed":
                abs(r["energy_error"]) < 1e-5,

            "Condenser HX closure":
                abs(r["condenser_residual"])
                < max(
                    1e-5,
                    1e-7 * r["Q_cond"],
                ),
        }

        return checks


# ============================================================
# 5. DISPLAY FUNCTIONS
# ============================================================

def print_input_summary(model):
    c = model.c

    print("\n" + "=" * 82)
    print("MODEL INPUT SUMMARY")
    print("=" * 82)

    rows = [
        ("Working fluid", model.fluid),
        ("Critical temperature", f"{model.Tc:.3f} K"),
        ("Exhaust inlet temperature", f"{model.T_ex_in:.3f} K"),
        ("Exhaust mass flow", f"{model.m_dot_ex:.4f} kg/s"),
        ("Exhaust cp", f"{model.cp_ex:.4f} kJ/kg-K"),
        ("Evaporation temperature", f"{model.T_evap:.3f} K"),
        ("Evaporation pressure", f"{model.P_evap:.3f} kPa"),
        ("Turbine efficiency", f"{model.eta_t:.4f}"),
        ("Pump efficiency", f"{model.eta_p:.4f}"),
        ("Ambient temperature", f"{model.T_ambient:.3f} K"),
        ("Cooling-air cp", f"{model.cp_air:.4f} kJ/kg-K"),
        ("Reference air flow", f"{model.m_air_ref:.4f} kg/s"),
        ("Evaporator UA", f"{model.UA_evap:.4f} kW/K"),
        ("Condenser reference UA", f"{model.UA_cond_ref:.4f} kW/K"),
        ("UA airflow exponent", f"{model.n_UA:.4f}"),
        ("Reference fan power", f"{model.W_fan_ref:.4f} kW"),
        ("Fan exponent", f"{model.fan_exponent:.4f}"),
        ("Dead-state T0", f"{model.T0:.3f} K"),
    ]

    for name, value in rows:
        print(f"{name:<34}: {value}")


def print_state_3(model):
    print("\n" + "=" * 82)
    print("STATE 3 — TURBINE INLET")
    print("=" * 82)
    print(f"T3                         : {model.T_evap:.5f} K")
    print(f"P3                         : {model.P_evap:.5f} kPa")
    print(f"h3                         : {model.h3:.5f} kJ/kg")
    print(f"s3                         : {model.s3:.7f} kJ/kg-K")


def print_operating_point(r, title="OPERATING POINT"):
    print("\n" + "=" * 82)
    print(title)
    print("=" * 82)

    items = [
        ("Cooling-air flow", f"{r['m_air']:.5f} kg/s"),
        ("Exhaust outlet temperature", f"{r['T_ex_out']:.5f} K"),
        ("Evaporator heat input", f"{r['Q_evap']:.5f} kW"),
        ("Working-fluid flow", f"{r['m_wf']:.7f} kg/s"),
        ("Condenser temperature", f"{r['T_cond']:.5f} K"),
        ("Condenser pressure", f"{r['P_cond']:.5f} kPa"),
        ("Cooling-air outlet", f"{r['T_air_out']:.5f} K"),
        ("Condenser UA", f"{r['UA_cond']:.5f} kW/K"),
        ("Turbine power", f"{r['Wt']:.5f} kW"),
        ("Pump power", f"{r['Wp']:.5f} kW"),
        ("ORC net power", f"{r['Wnet']:.5f} kW"),
        ("Fan power", f"{r['W_fan']:.5f} kW"),
        ("System net power", f"{r['W_system']:.5f} kW"),
        ("ORC thermal efficiency", f"{r['eta_th']*100:.5f} %"),
        ("System efficiency", f"{r['eta_sys']*100:.5f} %"),
        ("Energy balance error", f"{r['energy_error']:.5e} kW"),
    ]

    for name, value in items:
        print(f"{name:<34}: {value}")


# ============================================================
# 6. CALIBRATION
# ============================================================

def calibration_residual(model, log_params):
    ua_evap_trial = math.exp(log_params[0])
    ua_cond_trial = math.exp(log_params[1])

    try:
        r = model.operating_point(
            model.m_air_ref,
            ua_evap_trial,
            ua_cond_trial,
        )

        if r is None or not np.isfinite(r["W_system"]):
            return np.array([100.0, 100.0])

        power_res = (
            r["W_system"] - model.W_net_target
        ) / model.W_net_target

        eta_res = (
            r["eta_sys"] - model.eta_sys_target
        ) / model.eta_sys_target

        return np.array([power_res, eta_res])

    except Exception:
        return np.array([100.0, 100.0])


def calibrate_model(model):
    print("\n" + "=" * 82)
    print("TWO-PARAMETER NOMINAL CALIBRATION")
    print("=" * 82)
    print(
        "The model fits UA_evap and UA_cond_ref to the user-entered "
        "nominal targets."
    )
    print(
        "The fitted UAs are calibration parameters, not automatically "
        "literature-reported values."
    )

    x0 = np.log([
        model.UA_evap,
        model.UA_cond_ref,
    ])

    fit = least_squares(
        lambda x: calibration_residual(model, x),
        x0,
        bounds=(
            np.log([0.1, 0.1]),
            np.log([200.0, 500.0]),
        ),
        xtol=1e-8,
        ftol=1e-8,
        gtol=1e-8,
        max_nfev=60,
        verbose=0,
    )

    ua_evap_cal = math.exp(fit.x[0])
    ua_cond_cal = math.exp(fit.x[1])

    calibrated = model.operating_point(
        model.m_air_ref,
        ua_evap_cal,
        ua_cond_cal,
    )

    model.UA_evap = ua_evap_cal
    model.UA_cond_ref = ua_cond_cal

    print(f"Calibrated UA_evap        : {ua_evap_cal:.7f} kW/K")
    print(f"Calibrated UA_cond_ref    : {ua_cond_cal:.7f} kW/K")
    print(f"Residual norm              : {np.linalg.norm(fit.fun):.7e}")
    print(f"System net power           : {calibrated['W_system']:.7f} kW")
    print(
        f"System efficiency          : "
        f"{calibrated['eta_sys']*100:.7f} %"
    )
    print(
        f"Exhaust outlet temperature : "
        f"{calibrated['T_ex_out']:.7f} K"
    )
    print(
        f"Condenser temperature      : "
        f"{calibrated['T_cond']:.7f} K"
    )

    return calibrated


# ============================================================
# 7. AIRFLOW STUDY
# ============================================================

def run_airflow_study(model, airflow_values):
    rows = []

    for m_air in airflow_values:
        r = model.operating_point(m_air)

        if r is None:
            rows.append({
                "m_air": m_air,
                "T_cond": np.nan,
                "T_air_out": np.nan,
                "m_wf": np.nan,
                "Wt": np.nan,
                "Wp": np.nan,
                "Wnet": np.nan,
                "W_fan": np.nan,
                "W_system": np.nan,
                "eta_th": np.nan,
                "eta_sys": np.nan,
            })
        else:
            rows.append({
                "m_air": m_air,
                "T_cond": r["T_cond"],
                "T_air_out": r["T_air_out"],
                "m_wf": r["m_wf"],
                "Wt": r["Wt"],
                "Wp": r["Wp"],
                "Wnet": r["Wnet"],
                "W_fan": r["W_fan"],
                "W_system": r["W_system"],
                "eta_th": r["eta_th"] * 100.0,
                "eta_sys": r["eta_sys"] * 100.0,
            })

    return rows


def print_airflow_table(rows, title="AIRFLOW STUDY"):
    print("\n" + "=" * 112)
    print(title)
    print("=" * 112)
    print(
        f"{'Airflow':>10}"
        f"{'Tcond(C)':>12}"
        f"{'Tair,out(C)':>15}"
        f"{'m_wf':>12}"
        f"{'Wnet':>12}"
        f"{'Wfan':>12}"
        f"{'Wsystem':>14}"
        f"{'eta_sys(%)':>14}"
    )
    print("-" * 112)

    for r in rows:
        if not np.isfinite(r["T_cond"]):
            print(f"{r['m_air']:10.3f}{'NO SOLUTION':>35}")
            continue

        print(
            f"{r['m_air']:10.3f}"
            f"{r['T_cond']-273.15:12.3f}"
            f"{r['T_air_out']-273.15:15.3f}"
            f"{r['m_wf']:12.6f}"
            f"{r['Wnet']:12.3f}"
            f"{r['W_fan']:12.3f}"
            f"{r['W_system']:14.3f}"
            f"{r['eta_sys']:14.4f}"
        )


def find_optimum(rows):
    valid = [
        r for r in rows
        if np.isfinite(r["W_system"])
    ]

    if not valid:
        return None

    return max(
        valid,
        key=lambda r: r["W_system"],
    )


# ============================================================
# 8. REFERENCE / LITERATURE TREND CHECKS
# ============================================================

def run_reference_trends(model, config):
    print("\n" + "=" * 100)
    print("REFERENCE TREND CHECKS — LOCKED MODEL PARAMETERS")
    print("=" * 100)
    print(
        "These are trend/prediction checks. Calibration parameters remain "
        "fixed during the sweeps."
    )

    saved = (
        model.T_ex_in,
        model.m_dot_ex,
        model.T_ambient,
    )

    # Exhaust temperature sweep
    print("\nEXHAUST-TEMPERATURE SWEEP")
    print(
        f"{'T_ex,in(K)':>14}"
        f"{'Wsystem(kW)':>16}"
        f"{'eta_sys(%)':>15}"
        f"{'T_ex,out(K)':>16}"
    )
    print("-" * 65)

    temp_rows = []

    for T in config["exhaust_temperature_points"]:
        model.T_ex_in = float(T)
        model.m_dot_ex = config["m_dot_ex"]
        model.T_ambient = config["T_ambient"]

        try:
            r = model.operating_point(
                config["m_air_ref"]
            )
        except Exception:
            r = None

        if r is not None:
            temp_rows.append({
                "T_ex_in": T,
                "Wsystem": r["W_system"],
                "eta_sys": r["eta_sys"] * 100,
                "T_ex_out": r["T_ex_out"],
            })

            print(
                f"{T:14.3f}"
                f"{r['W_system']:16.3f}"
                f"{r['eta_sys']*100:15.4f}"
                f"{r['T_ex_out']:16.3f}"
            )
        else:
            print(f"{T:14.3f}{'NO SOLUTION':>35}")

    # Exhaust mass-flow sweep
    print("\nEXHAUST-MASS-FLOW SWEEP")
    print(
        f"{'m_ex(kg/s)':>14}"
        f"{'Wsystem(kW)':>16}"
        f"{'eta_sys(%)':>15}"
        f"{'T_ex,out(K)':>16}"
    )
    print("-" * 65)

    flow_rows = []

    for m in config["exhaust_flow_points"]:
        model.T_ex_in = config["T_ex_in"]
        model.m_dot_ex = float(m)
        model.T_ambient = config["T_ambient"]

        try:
            r = model.operating_point(
                config["m_air_ref"]
            )
        except Exception:
            r = None

        if r is not None:
            flow_rows.append({
                "m_ex": m,
                "Wsystem": r["W_system"],
                "eta_sys": r["eta_sys"] * 100,
                "T_ex_out": r["T_ex_out"],
            })

            print(
                f"{m:14.4f}"
                f"{r['W_system']:16.3f}"
                f"{r['eta_sys']*100:15.4f}"
                f"{r['T_ex_out']:16.3f}"
            )
        else:
            print(f"{m:14.4f}{'NO SOLUTION':>35}")

    # Ambient-temperature sweep
    print("\nAMBIENT-TEMPERATURE SWEEP")
    print(
        f"{'T_amb(C)':>14}"
        f"{'Wsystem(kW)':>16}"
        f"{'eta_sys(%)':>15}"
        f"{'Tcond(C)':>14}"
    )
    print("-" * 65)

    ambient_rows = []

    for T_C in config["ambient_points_C"]:
        model.T_ex_in = config["T_ex_in"]
        model.m_dot_ex = config["m_dot_ex"]
        model.T_ambient = float(T_C) + 273.15

        try:
            r = model.operating_point(
                config["m_air_ref"]
            )
        except Exception:
            r = None

        if r is not None:
            ambient_rows.append({
                "T_ambient_C": T_C,
                "Wsystem": r["W_system"],
                "eta_sys": r["eta_sys"] * 100,
                "Tcond_C": r["T_cond"] - 273.15,
            })

            print(
                f"{T_C:14.3f}"
                f"{r['W_system']:16.3f}"
                f"{r['eta_sys']*100:15.4f}"
                f"{r['T_cond']-273.15:14.3f}"
            )
        else:
            print(f"{T_C:14.3f}{'NO SOLUTION':>35}")

    # Restore nominal conditions.
    (
        model.T_ex_in,
        model.m_dot_ex,
        model.T_ambient,
    ) = saved

    return {
        "temperature": temp_rows,
        "flow": flow_rows,
        "ambient": ambient_rows,
    }


# ============================================================
# 9. CSV EXPORT
# ============================================================

def write_csv(path, rows):
    if not rows:
        return

    path = Path(path)
    keys = list(rows[0].keys())

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=keys,
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path.resolve()}")


# ============================================================
# 10. MAIN PROGRAM
# ============================================================

def main():
    config = get_user_config()

    errors = validate_config(config)

    if errors:
        print("\n" + "=" * 82)
        print("INPUT VALIDATION FAILED")
        print("=" * 82)

        for error in errors:
            print("ERROR:", error)

        print("\nCorrect the inputs and run the program again.")
        return

    model = ORCModel(config)

    print_input_summary(model)
    print_state_3(model)

    # --------------------------------------------------------
    # Initial nominal point
    # --------------------------------------------------------

    print("\n" + "=" * 82)
    print("INITIAL NOMINAL OPERATING POINT")
    print("=" * 82)

    try:
        nominal_initial = model.operating_point(
            model.m_air_ref
        )
    except Exception as exc:
        print("The nominal point could not be solved.")
        print("Reason:", exc)
        return

    if nominal_initial is None:
        print(
            "No physically feasible nominal solution was found. "
            "Check condenser/evaporator temperatures, UA values, "
            "efficiencies and mass flows."
        )
        return

    print_operating_point(
        nominal_initial,
        "INITIAL NOMINAL OPERATING POINT",
    )

    # --------------------------------------------------------
    # Calibration
    # --------------------------------------------------------

    if config["run_calibration"]:
        try:
            final_nominal = calibrate_model(model)
        except Exception as exc:
            print("\nCalibration failed:", exc)
            print(
                "The program will continue using the user-entered "
                "UA values."
            )
            final_nominal = model.operating_point(
                model.m_air_ref
            )
    else:
        final_nominal = nominal_initial

    print_operating_point(
        final_nominal,
        "FINAL NOMINAL OPERATING POINT",
    )

    # --------------------------------------------------------
    # Final nominal target comparison
    # --------------------------------------------------------

    print("\n" + "=" * 82)
    print("NOMINAL TARGET COMPARISON")
    print("=" * 82)
    print(
        f"Target system power      : "
        f"{model.W_net_target:.6f} kW"
    )
    print(
        f"Model system power       : "
        f"{final_nominal['W_system']:.6f} kW"
    )
    print(
        f"Power difference         : "
        f"{final_nominal['W_system'] - model.W_net_target:.6f} kW"
    )
    print(
        f"Target system efficiency : "
        f"{model.eta_sys_target*100:.6f} %"
    )
    print(
        f"Model system efficiency  : "
        f"{final_nominal['eta_sys']*100:.6f} %"
    )
    print(
        f"Efficiency difference    : "
        f"{(final_nominal['eta_sys'] - model.eta_sys_target)*100:.6f} "
        f"percentage points"
    )

    # --------------------------------------------------------
    # Airflow study
    # --------------------------------------------------------

    airflow_rows = []

    if config["run_airflow_study"]:
        airflow_rows = run_airflow_study(
            model,
            config["airflow_values"],
        )

        print_airflow_table(
            airflow_rows,
            "COUPLED CONDENSER + COOLING-AIRFLOW STUDY",
        )

        best = find_optimum(airflow_rows)

        if best is not None:
            print("\n" + "=" * 82)
            print("AIRFLOW OPTIMUM — MODEL PREDICTION")
            print("=" * 82)

            print(
                f"Cooling-air flow      : "
                f"{best['m_air']:.6f} kg/s"
            )
            print(
                f"Condenser temperature : "
                f"{best['T_cond']:.6f} K"
            )
            best_cycle = model.cycle_at_Tcond(
                best["T_cond"],
                final_nominal["Q_evap"],
            )
            print(
                f"Condenser pressure    : "
                f"{best_cycle['P_cond']:.6f} kPa"
            )
            print(
                f"Air outlet temperature: "
                f"{best['T_air_out']:.6f} K"
            )
            print(
                f"Working-fluid flow    : "
                f"{best['m_wf']:.7f} kg/s"
            )
            print(
                f"System net power      : "
                f"{best['W_system']:.6f} kW"
            )
            print(
                f"Fan power             : "
                f"{best['W_fan']:.6f} kW"
            )
            print(
                f"System efficiency     : "
                f"{best['eta_sys']:.6f} %"
            )

    # --------------------------------------------------------
    # Reference trend checks
    # --------------------------------------------------------

    trend_rows = {}

    if config["run_wei_trends"]:
        trend_rows = run_reference_trends(
            model,
            config,
        )

    # --------------------------------------------------------
    # Exergy analysis
    # --------------------------------------------------------

    if config["run_exergy"]:
        print("\n" + "=" * 90)
        print("PHYSICS / EXERGY AUDIT — FINAL NOMINAL MODEL")
        print("=" * 90)

        audit = model.exergy_audit(
            final_nominal
        )

        checks = model.physical_checks(
            final_nominal
        )

        checks["Exergy balance closed"] = (
            abs(audit["exergy_residual"]) < 1e-5
        )

        print("\nPHYSICAL FEASIBILITY CHECKS")

        for name, passed in checks.items():
            print(
                f"{'PASS' if passed else 'FAIL':>5} : {name}"
            )

        print("\nCOMPONENT EXERGY DESTRUCTION")

        print(
            f"Pump                    : "
            f"{audit['I_pump']:.6f} kW"
        )
        print(
            f"Evaporator              : "
            f"{audit['I_evap']:.6f} kW"
        )
        print(
            f"Turbine                 : "
            f"{audit['I_turbine']:.6f} kW"
        )
        print(
            f"Condenser               : "
            f"{audit['I_condenser']:.6f} kW"
        )
        print(
            f"Total component I       : "
            f"{audit['I_total_components']:.6f} kW"
        )
        print(
            f"Exhaust physical exergy : "
            f"{audit['Ex_exhaust']:.6f} kW"
        )
        print(
            f"Air outlet exergy       : "
            f"{audit['Ex_air_out']:.6f} kW"
        )
        print(
            f"ORC exergy efficiency   : "
            f"{audit['exergy_eff']*100:.6f} %"
        )
        print(
            f"System exergy indicator : "
            f"{audit['system_exergy_eff']*100:.6f} %"
        )
        print(
            f"Fan power               : "
            f"{final_nominal['W_fan']:.6f} kW"
        )
        print(
            f"Exergy residual         : "
            f"{audit['exergy_residual']:.6e} kW"
        )

        if airflow_rows:
            failed = []

            for row in airflow_rows:
                if not np.isfinite(row["T_cond"]):
                    failed.append(
                        (row["m_air"], ["NO SOLUTION"])
                    )
                    continue

                r = model.operating_point(
                    row["m_air"]
                )

                row_checks = model.physical_checks(r)

                bad = [
                    name
                    for name, passed
                    in row_checks.items()
                    if not passed
                ]

                if bad:
                    failed.append(
                        (row["m_air"], bad)
                    )

            print("\nAIRFLOW-SWEEP PHYSICAL CHECK")

            if not failed:
                print(
                    "PASS : all solved airflow points satisfy "
                    "the physical checks."
                )
            else:
                print(
                    "FAIL : some airflow points require attention."
                )

                for m_air, bad in failed:
                    print(
                        f"  {m_air:.4f} kg/s -> {bad}"
                    )

    # --------------------------------------------------------
    # Export
    # --------------------------------------------------------

    if config["export_csv"]:
        if airflow_rows:
            write_csv(
                "orc_airflow_results.csv",
                airflow_rows,
            )

        if trend_rows:
            if trend_rows.get("temperature"):
                write_csv(
                    "orc_exhaust_temperature_trend.csv",
                    trend_rows["temperature"],
                )

            if trend_rows.get("flow"):
                write_csv(
                    "orc_exhaust_flow_trend.csv",
                    trend_rows["flow"],
                )

            if trend_rows.get("ambient"):
                write_csv(
                    "orc_ambient_temperature_trend.csv",
                    trend_rows["ambient"],
                )

    # --------------------------------------------------------
    # Final status
    # --------------------------------------------------------

    print("\n" + "=" * 82)
    print("RUN COMPLETE")
    print("=" * 82)
    print("All major operating assumptions were user-configurable.")
    print(
        "Thermodynamic properties were calculated by CoolProp rather "
        "than manually entered."
    )
    print(
        "If calibration was enabled, the fitted UA values should be "
        "reported as model/calibration parameters."
    )


if __name__ == "__main__":
    main()
