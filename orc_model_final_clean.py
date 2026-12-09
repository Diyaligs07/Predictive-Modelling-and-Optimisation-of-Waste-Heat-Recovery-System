"""
Corrected ORC model for HFC-245fa (R245fa)
Gas-turbine exhaust heat source, finite-UA evaporator,
coupled air-cooled condenser, fan power, validation and studies.

IMPORTANT:
- Values explicitly identified as assumptions/calibration parameters are not
  presented as data reported by Wei et al.
- The model has ONE authoritative ORC state calculation.
- The condenser temperature is solved from the refrigerant-side duty,
  air-side energy balance and condenser UA relation.
- The nominal validation point is evaluated separately from the airflow
  optimization; the optimization is not used as the validation point.
"""

import math
import numpy as np
from scipy.optimize import brentq, least_squares
from CoolProp.CoolProp import PropsSI


# ============================================================
# 0. GLOBAL SETTINGS AND FLUID
# ============================================================

fluid = "R245fa"

# Reference / validation condition from the project source
T_ex_in = 650.0          # K
m_dot_ex = 5.7           # kg/s
T_ambient = 279.15       # K (6 degC)
cp_ex = 1.07             # kJ/kg-K; engineering assumption

# Wei reference targets used only for comparison/calibration
W_net_target = 100.0     # kW
eta_sys_target = 0.097   # fraction

# ORC design assumptions
T_evap = 400.0           # K
eta_t = 0.80             # turbine isentropic efficiency; assumption
eta_p = 0.75             # pump isentropic efficiency; assumption

# Evaporator conductance: not directly reported by Wei et al.
UA_evap = 5.0            # kW/K; initial engineering/calibration value

# Condenser air side
cp_air = 1.005           # kJ/kg-K; engineering assumption
m_air_ref = 37.5         # kg/s; reference point in the reported optimum region
UA_cond_ref = 25.0       # kW/K; engineering/calibration parameter
n_UA = 0.80              # UA-airflow exponent; engineering assumption

# Fan model. Wei gives W_f = n*w but not enough numerical data for a
# unique fan curve. Cubic scaling is an engineering approximation.
W_fan_ref = 5.0          # kW at m_air_ref; engineering assumption
fan_exponent = 3.0

# Initial condenser temperature used only for a simple fixed-Tcond sensitivity.
T_cond_reference = 318.15    # K = 45 degC

# Airflow study range
air_flow_rates = np.array(
    [18, 20, 25, 30, 35, 37.5, 40, 45, 50, 60, 70, 80, 95],
    dtype=float,
)


# ============================================================
# 1. BASIC HELPERS
# ============================================================

def h_PT(P_kPa, T_K):
    return PropsSI("H", "P", P_kPa * 1000.0, "T", T_K, fluid) / 1000.0


def s_PT(P_kPa, T_K):
    return PropsSI("S", "P", P_kPa * 1000.0, "T", T_K, fluid) / 1000.0


def lmtd(dt1, dt2):
    """Log-mean temperature difference in K."""
    if dt1 <= 0.0 or dt2 <= 0.0:
        raise ValueError("LMTD terminal differences must be positive.")
    if abs(dt1 - dt2) < 1e-10:
        return dt1
    return (dt1 - dt2) / math.log(dt1 / dt2)


# ============================================================
# 2. CRITICAL TEMPERATURE AND INPUT SUMMARY
# ============================================================

Tc = PropsSI("Tcrit", fluid)

print("\n" + "=" * 78)
print("HFC-245fa ORC MODEL — CORRECTED INTEGRATED VERSION")
print("=" * 78)
print(f"Fluid                         : {fluid}")
print(f"Critical temperature          : {Tc:.3f} K")
print(f"Exhaust inlet temperature    : {T_ex_in:.2f} K")
print(f"Exhaust mass flow             : {m_dot_ex:.2f} kg/s")
print(f"Ambient / cooling-air inlet   : {T_ambient:.2f} K")
print(f"Evaporation temperature       : {T_evap:.2f} K")
print(f"Turbine efficiency            : {eta_t:.3f}")
print(f"Pump efficiency               : {eta_p:.3f}")
print(f"Initial evaporator UA         : {UA_evap:.3f} kW/K")
print(f"Condenser reference UA        : {UA_cond_ref:.3f} kW/K")
print(f"Reference cooling-air flow    : {m_air_ref:.2f} kg/s")
print(f"Reference fan power           : {W_fan_ref:.3f} kW")


# ============================================================
# 3. STATE 3 — TURBINE INLET
# ============================================================

P_evap = PropsSI("P", "T", T_evap, "Q", 1, fluid) / 1000.0
h3 = PropsSI("H", "T", T_evap, "Q", 1, fluid) / 1000.0
s3 = PropsSI("S", "T", T_evap, "Q", 1, fluid) / 1000.0

print("\n" + "=" * 78)
print("STATE 3 — TURBINE INLET")
print("=" * 78)
print(f"T3                            : {T_evap:.3f} K")
print(f"P3                            : {P_evap:.3f} kPa")
print(f"h3                            : {h3:.3f} kJ/kg")
print(f"s3                            : {s3:.5f} kJ/kg-K")


# ============================================================
# 4. FINITE-UA EVAPORATOR
# ============================================================

def evaporator_model(UA_evap_value):
    """
    Solve exhaust outlet temperature from:

        Q = m_ex cp_ex (T_ex,in - T_ex,out)
        Q = UA_evap * LMTD

    The working fluid evaporates approximately at constant T_evap.
    """
    if UA_evap_value <= 0:
        raise ValueError("UA_evap must be positive.")

    dt1 = T_ex_in - T_evap
    if dt1 <= 0:
        raise ValueError("Exhaust inlet temperature must exceed T_evap.")

    def residual(T_ex_out):
        dt2 = T_ex_out - T_evap
        if dt2 <= 0 or dt2 >= dt1:
            return np.nan
        q_hx = UA_evap_value * lmtd(dt1, dt2)
        q_ex = m_dot_ex * cp_ex * (T_ex_in - T_ex_out)
        return q_hx - q_ex

    T_low = T_evap + 1e-7
    T_high = T_ex_in - 1e-7

    T_ex_out = brentq(residual, T_low, T_high, xtol=1e-9)

    Q_evap = m_dot_ex * cp_ex * (T_ex_in - T_ex_out)
    q_evap = None  # calculated after pump state is known
    dt2 = T_ex_out - T_evap
    LMTD = lmtd(dt1, dt2)

    return {
        "T_ex_out": T_ex_out,
        "Q_evap": Q_evap,
        "LMTD": LMTD,
        "UA": UA_evap_value,
    }


# ============================================================
# 5. AUTHORITATIVE ORC STATE CALCULATION
# ============================================================

def cycle_at_Tcond(T_cond, Q_evap, validate=True):
    """
    Calculate the complete ORC at a specified condenser temperature.

    This is the ONLY place where states 1, 2, 4 and the ORC power balance
    are calculated. It prevents duplicated/inconsistent calculations.
    """
    if not (T_ambient < T_cond < T_evap):
        return None
    if Q_evap <= 0:
        return None

    # State 1: saturated liquid at condenser pressure
    P_cond = PropsSI("P", "T", T_cond, "Q", 0, fluid) / 1000.0
    h1 = PropsSI("H", "T", T_cond, "Q", 0, fluid) / 1000.0
    s1 = PropsSI("S", "T", T_cond, "Q", 0, fluid) / 1000.0

    # Pump: 1 -> 2
    h2s = PropsSI(
        "H", "P", P_evap * 1000.0, "S", s1 * 1000.0, fluid
    ) / 1000.0
    wp_ideal = h2s - h1
    wp = wp_ideal / eta_p
    h2 = h1 + wp
    T2 = PropsSI(
        "T", "P", P_evap * 1000.0, "H", h2 * 1000.0, fluid
    )
    s2 = PropsSI(
        "S", "P", P_evap * 1000.0, "H", h2 * 1000.0, fluid
    ) / 1000.0

    q_evap = h3 - h2
    if q_evap <= 0:
        return None

    # Working-fluid mass flow follows from the actual evaporator duty.
    m_wf = Q_evap / q_evap

    # Turbine: 3 -> 4
    h4s = PropsSI(
        "H", "P", P_cond * 1000.0, "S", s3 * 1000.0, fluid
    ) / 1000.0
    wt_ideal = h3 - h4s
    wt = eta_t * wt_ideal
    h4a = h3 - wt

    if h4a <= h1:
        return None

    T4a = PropsSI(
        "T", "P", P_cond * 1000.0, "H", h4a * 1000.0, fluid
    )
    s4a = PropsSI(
        "S", "P", P_cond * 1000.0, "H", h4a * 1000.0, fluid
    ) / 1000.0

    # Powers and heat rejection
    Wp = m_wf * wp
    Wt = m_wf * wt
    Wnet = Wt - Wp

    q_cond = h4a - h1
    Q_cond = m_wf * q_cond

    # Cycle energy balance
    energy_error = (Q_evap + Wp) - (Q_cond + Wt)

    if validate and abs(energy_error) > max(1e-5, 1e-7 * Q_evap):
        raise RuntimeError(
            f"ORC energy balance failed: error = {energy_error:.6e} kW"
        )

    eta_th = Wnet / Q_evap

    return {
        "T_cond": T_cond,
        "P_cond": P_cond,
        "h1": h1,
        "s1": s1,
        "s2": s2,
        "h2s": h2s,
        "h2": h2,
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


# ============================================================
# 6. COUPLED AIR-COOLED CONDENSER
# ============================================================

def condenser_result(T_cond, m_air, Q_evap, UA_cond_ref_value=None):
    """
    Evaluate condenser at a trial T_cond.

    Refrigerant side:
        Q_cond = m_wf (h4a-h1)

    Air side:
        Q_cond = m_air cp_air (T_air,out-T_air,in)

    Heat exchanger:
        Q_cond = UA LMTD
    """
    if UA_cond_ref_value is None:
        UA_cond_ref_value = UA_cond_ref

    cycle = cycle_at_Tcond(T_cond, Q_evap)
    if cycle is None or m_air <= 0:
        return None

    T_air_out = T_ambient + cycle["Q_cond"] / (m_air * cp_air)

    if T_air_out <= T_ambient or T_air_out >= T_cond:
        return None

    dt1 = T_cond - T_ambient
    dt2 = T_cond - T_air_out
    if dt1 <= 0 or dt2 <= 0:
        return None

    LMTD = lmtd(dt1, dt2)

    UA = UA_cond_ref_value * (m_air / m_air_ref) ** n_UA
    Q_HX = UA * LMTD
    residual = Q_HX - cycle["Q_cond"]

    return {
        **cycle,
        "m_air": m_air,
        "T_air_in": T_ambient,
        "T_air_out": T_air_out,
        "DeltaT1_cond": dt1,
        "DeltaT2_cond": dt2,
        "LMTD_cond": LMTD,
        "UA_cond": UA,
        "Q_HX": Q_HX,
        "condenser_residual": residual,
    }


def solve_condenser(m_air, Q_evap, UA_cond_ref_value=None):
    """Solve UA*LMTD - Q_cond = 0 for T_cond."""
    T_low = T_ambient + 0.05
    T_high = T_evap - 0.05

    # Scan first so the routine is robust to invalid property regions or
    # a residual that is not bracketed at the full interval.
    grid = np.linspace(T_low, T_high, 120)
    valid = []

    for T in grid:
        try:
            r = condenser_result(T, m_air, Q_evap, UA_cond_ref_value)
            if r is not None and np.isfinite(r["condenser_residual"]):
                valid.append((T, r["condenser_residual"]))
        except Exception:
            continue

    for (T1, f1), (T2, f2) in zip(valid[:-1], valid[1:]):
        if f1 == 0:
            return condenser_result(T1, m_air, Q_evap, UA_cond_ref_value)
        if f1 * f2 < 0:
            root = brentq(
                lambda T: condenser_result(
                    T, m_air, Q_evap, UA_cond_ref_value
                )["condenser_residual"],
                T1,
                T2,
                xtol=1e-8,
            )
            return condenser_result(
                root, m_air, Q_evap, UA_cond_ref_value
            )

    return None


# ============================================================
# 7. FAN POWER
# ============================================================

def fan_power(m_air):
    if m_air <= 0:
        return np.nan
    return W_fan_ref * (m_air / m_air_ref) ** fan_exponent


# ============================================================
# 8. COMPLETE OPERATING POINT
# ============================================================

def operating_point(m_air, UA_evap_value=UA_evap, UA_cond_ref_value=UA_cond_ref):
    """Run evaporator + ORC + condenser + fan for one airflow."""
    evap = evaporator_model(UA_evap_value)
    cond = solve_condenser(
        m_air,
        evap["Q_evap"],
        UA_cond_ref_value,
    )

    if cond is None:
        return None

    Wfan = fan_power(m_air)
    Wsystem = cond["Wnet"] - Wfan

    # Exhaust heat actually recovered from the exhaust stream
    Q_exhaust = evap["Q_evap"]
    eta_sys = Wsystem / Q_exhaust if Q_exhaust > 0 else np.nan

    # Physical exergy decrease of the exhaust stream relative to T_ambient.
    # cp_ex is treated as constant, consistent with the evaporator model.
    ex_exhaust = m_dot_ex * cp_ex * (
        (T_ex_in - evap["T_ex_out"])
        - T_ambient * math.log(T_ex_in / evap["T_ex_out"])
    )
    ex_eff = Wsystem / ex_exhaust if ex_exhaust > 0 else np.nan

    return {
        **evap,
        **cond,
        "W_fan": Wfan,
        "W_system": Wsystem,
        "eta_sys": eta_sys,
        "Q_exhaust": Q_exhaust,
        "Ex_exhaust": ex_exhaust,
        "ex_eff": ex_eff,
    }


# ============================================================
# 9. NOMINAL MODEL WITH CURRENT PARAMETERS
# ============================================================

nominal = operating_point(
    m_air_ref,
    UA_evap,
    UA_cond_ref,
)

if nominal is None:
    raise RuntimeError("Nominal operating point is not physically feasible.")


# ============================================================
# 10. PRINT NOMINAL RESULT
# ============================================================

print("\n" + "=" * 78)
print("NOMINAL COUPLED OPERATING POINT")
print("=" * 78)
print(f"Cooling-air flow             : {m_air_ref:.3f} kg/s")
print(f"Exhaust outlet temperature   : {nominal['T_ex_out']:.3f} K")
print(f"Evaporator heat input        : {nominal['Q_evap']:.3f} kW")
print(f"Working-fluid flow           : {nominal['m_wf']:.5f} kg/s")
print(f"Condenser temperature        : {nominal['T_cond']:.3f} K")
print(f"Condenser pressure           : {nominal['P_cond']:.3f} kPa")
print(f"Cooling-air outlet            : {nominal['T_air_out']:.3f} K")
print(f"Condenser UA                 : {nominal['UA_cond']:.3f} kW/K")
print(f"Turbine power                : {nominal['Wt']:.3f} kW")
print(f"Pump power                   : {nominal['Wp']:.3f} kW")
print(f"ORC net power                : {nominal['Wnet']:.3f} kW")
print(f"Fan power                    : {nominal['W_fan']:.3f} kW")
print(f"System net power             : {nominal['W_system']:.3f} kW")
print(f"Thermal efficiency           : {nominal['eta_th'] * 100:.3f} %")
print(f"System efficiency             : {nominal['eta_sys'] * 100:.3f} %")
print(f"Energy balance error         : {nominal['energy_error']:.3e} kW")


# ============================================================
# 11. FIXED-CONDENSER-TEMPERATURE SENSITIVITY
# ============================================================

T_cond_list = np.array([313.15, 318.15, 323.15, 328.15])

print("\n" + "=" * 95)
print("CONDENSER TEMPERATURE SENSITIVITY — FIXED EVAPORATOR DUTY")
print("=" * 95)
print(
    f"{'Tcond(C)':>10}{'Pcond(kPa)':>14}{'Wt(kW)':>12}"
    f"{'Wp(kW)':>12}{'Wnet(kW)':>14}{'eta_th(%)':>14}"
)
print("-" * 95)

for T_test in T_cond_list:
    r = cycle_at_Tcond(T_test, nominal["Q_evap"])
    if r is None:
        continue
    print(
        f"{T_test - 273.15:10.1f}"
        f"{r['P_cond']:14.2f}"
        f"{r['Wt']:12.2f}"
        f"{r['Wp']:12.2f}"
        f"{r['Wnet']:14.2f}"
        f"{r['eta_th'] * 100:14.2f}"
    )


# ============================================================
# 12. AIRFLOW SWEEP
# ============================================================

results = []

for m_air in air_flow_rates:
    r = operating_point(m_air, UA_evap, UA_cond_ref)
    if r is None:
        results.append({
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
        results.append({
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

print("\n" + "=" * 110)
print("COUPLED CONDENSER + COOLING-AIRFLOW SWEEP")
print("=" * 110)
print(
    f"{'Airflow':>9}{'Tcond(C)':>11}{'Tair,out(C)':>14}"
    f"{'m_wf':>11}{'Wnet':>12}{'Wfan':>12}"
    f"{'Wsystem':>14}{'eta_sys(%)':>14}"
)
print("-" * 110)

for r in results:
    if not np.isfinite(r["T_cond"]):
        print(f"{r['m_air']:9.2f}{'NO SOLUTION':>25}")
        continue
    print(
        f"{r['m_air']:9.2f}"
        f"{r['T_cond'] - 273.15:11.2f}"
        f"{r['T_air_out'] - 273.15:14.2f}"
        f"{r['m_wf']:11.4f}"
        f"{r['Wnet']:12.2f}"
        f"{r['W_fan']:12.2f}"
        f"{r['W_system']:14.2f}"
        f"{r['eta_sys']:14.3f}"
    )


# ============================================================
# 13. AIRFLOW OPTIMUM — SEPARATE FROM VALIDATION
# ============================================================

valid_results = [r for r in results if np.isfinite(r["W_system"])]

if valid_results:
    best = max(valid_results, key=lambda r: r["W_system"])

    print("\n" + "=" * 78)
    print("AIRFLOW OPTIMUM — MODEL PREDICTION")
    print("=" * 78)
    print(f"Cooling-air flow             : {best['m_air']:.3f} kg/s")
    print(f"Condenser temperature        : {best['T_cond']:.3f} K")
    print(f"Cooling-air outlet           : {best['T_air_out']:.3f} K")
    print(f"Working-fluid flow           : {best['m_wf']:.5f} kg/s")
    print(f"ORC net power                : {best['Wnet']:.3f} kW")
    print(f"Fan power                    : {best['W_fan']:.3f} kW")
    print(f"System net power             : {best['W_system']:.3f} kW")
    print(f"System efficiency            : {best['eta_sys']:.3f} %")


# ============================================================
# 14. WEI NOMINAL VALIDATION — NO OPTIMIZATION USED
# ============================================================

print("\n" + "=" * 78)
print("WEI NOMINAL VALIDATION — CURRENT MODEL PARAMETERS")
print("=" * 78)
print(f"Reference exhaust temperature : {T_ex_in:.2f} K")
print(f"Reference exhaust flow        : {m_dot_ex:.2f} kg/s")
print(f"Reference ambient temperature : {T_ambient:.2f} K")
print(f"Reference cooling-air flow    : {m_air_ref:.2f} kg/s")
print(f"Target system power           : {W_net_target:.2f} kW")
print(f"Target system efficiency      : {eta_sys_target * 100:.2f} %")
print(f"Current model system power    : {nominal['W_system']:.3f} kW")
print(f"Current model efficiency      : {nominal['eta_sys'] * 100:.3f} %")
print(f"Power difference              : {nominal['W_system'] - W_net_target:.3f} kW")
print(f"Efficiency difference         : {(nominal['eta_sys'] - eta_sys_target) * 100:.3f} percentage points")


# ============================================================
# 15. OPTIONAL TWO-PARAMETER CALIBRATION TO NOMINAL TARGETS
# ============================================================
#
# This section is intentionally explicit. It does NOT claim that Wei
# reported UA values. It finds engineering/calibration values for
# UA_evap and UA_cond_ref that reproduce BOTH nominal targets at the
# chosen reference airflow.
#
# Because this uses the Wei targets to determine the parameters, the
# resulting nominal point is a CALIBRATED validation point. Trends at
# other operating conditions should then be treated as model predictions.
#
# Set RUN_CALIBRATION = True if you want the calibration performed.
#
# ============================================================

RUN_CALIBRATION = True


def calibration_residual(log_params):
    """Residuals in log-parameter space; parameters remain positive."""
    ua_evap_trial = math.exp(log_params[0])
    ua_cond_trial = math.exp(log_params[1])

    try:
        r = operating_point(
            m_air_ref,
            ua_evap_trial,
            ua_cond_trial,
        )
        if r is None or not np.isfinite(r["W_system"]):
            return np.array([100.0, 100.0])

        # Scale residuals so power and efficiency have comparable numerical weight.
        power_res = (r["W_system"] - W_net_target) / W_net_target
        eta_res = (r["eta_sys"] - eta_sys_target) / eta_sys_target
        return np.array([power_res, eta_res])
    except Exception:
        return np.array([100.0, 100.0])


if RUN_CALIBRATION:
    print("\n" + "=" * 78)
    print("TWO-PARAMETER NOMINAL CALIBRATION")
    print("=" * 78)
    print("Calibrating UA_evap and UA_cond_ref against the two Wei targets.")
    print("These fitted UAs are model parameters, not reported paper data.")

    x0 = np.log([UA_evap, UA_cond_ref])

    fit = least_squares(
        calibration_residual,
        x0,
        bounds=(np.log([0.1, 0.1]), np.log([200.0, 500.0])),
        xtol=1e-7,
        ftol=1e-7,
        gtol=1e-7,
        max_nfev=40,
        verbose=0,
    )

    UA_evap_cal = math.exp(fit.x[0])
    UA_cond_cal = math.exp(fit.x[1])
    calibrated = operating_point(
        m_air_ref,
        UA_evap_cal,
        UA_cond_cal,
    )

    print(f"Calibrated UA_evap           : {UA_evap_cal:.6f} kW/K")
    print(f"Calibrated UA_cond_ref       : {UA_cond_cal:.6f} kW/K")
    print(f"Calibration residual norm    : {np.linalg.norm(fit.fun):.6e}")
    print(f"Calibrated system power       : {calibrated['W_system']:.4f} kW")
    print(f"Calibrated system efficiency  : {calibrated['eta_sys'] * 100:.4f} %")
    print(f"Calibrated exhaust outlet     : {calibrated['T_ex_out']:.4f} K")
    print(f"Calibrated condenser temp     : {calibrated['T_cond']:.4f} K")

    # Use calibrated parameters for the final prediction studies.
    UA_evap_final = UA_evap_cal
    UA_cond_final = UA_cond_cal
else:
    UA_evap_final = UA_evap
    UA_cond_final = UA_cond_ref


# ============================================================
# 16. FINAL AIRFLOW STUDY USING LOCKED PARAMETERS
# ============================================================

final_results = []

for m_air in air_flow_rates:
    r = operating_point(m_air, UA_evap_final, UA_cond_final)
    if r is None:
        continue
    final_results.append(r)

print("\n" + "=" * 110)
print("FINAL AIRFLOW STUDY — LOCKED MODEL PARAMETERS")
print("=" * 110)
print(
    f"{'Airflow':>9}{'Tcond(C)':>11}{'Tair,out(C)':>14}"
    f"{'m_wf':>11}{'Wnet':>12}{'Wfan':>12}"
    f"{'Wsystem':>14}{'eta_sys(%)':>14}"
)
print("-" * 110)

for r in final_results:
    print(
        f"{r['m_air']:9.2f}"
        f"{r['T_cond'] - 273.15:11.2f}"
        f"{r['T_air_out'] - 273.15:14.2f}"
        f"{r['m_wf']:11.4f}"
        f"{r['Wnet']:12.2f}"
        f"{r['W_fan']:12.2f}"
        f"{r['W_system']:14.2f}"
        f"{r['eta_sys'] * 100:14.3f}"
    )


# ============================================================
# 17. FINAL OPTIMUM
# ============================================================

if final_results:
    final_best = max(final_results, key=lambda r: r["W_system"])

    print("\n" + "=" * 78)
    print("FINAL MODEL OPTIMUM")
    print("=" * 78)
    print(f"Cooling-air flow             : {final_best['m_air']:.3f} kg/s")
    print(f"Condenser temperature        : {final_best['T_cond']:.3f} K")
    print(f"Condenser pressure           : {final_best['P_cond']:.3f} kPa")
    print(f"Air outlet temperature       : {final_best['T_air_out']:.3f} K")
    print(f"Working-fluid flow           : {final_best['m_wf']:.5f} kg/s")
    print(f"Turbine power                : {final_best['Wt']:.3f} kW")
    print(f"Pump power                   : {final_best['Wp']:.3f} kW")
    print(f"ORC net power                : {final_best['Wnet']:.3f} kW")
    print(f"Fan power                    : {final_best['W_fan']:.3f} kW")
    print(f"System net power             : {final_best['W_system']:.3f} kW")
    print(f"Thermal efficiency           : {final_best['eta_th'] * 100:.3f} %")
    print(f"System efficiency            : {final_best['eta_sys'] * 100:.3f} %")


# ============================================================
# 18. FINAL NOMINAL CHECK AFTER CALIBRATION
# ============================================================

final_nominal = operating_point(
    m_air_ref,
    UA_evap_final,
    UA_cond_final,
)

print("\n" + "=" * 78)
print("FINAL NOMINAL CHECK")
print("=" * 78)
print(f"UA_evap used                 : {UA_evap_final:.6f} kW/K")
print(f"UA_cond_ref used             : {UA_cond_final:.6f} kW/K")
print(f"Nominal system power         : {final_nominal['W_system']:.4f} kW")
print(f"Wei target system power      : {W_net_target:.4f} kW")
print(f"Nominal system efficiency    : {final_nominal['eta_sys'] * 100:.4f} %")
print(f"Wei target system efficiency : {eta_sys_target * 100:.4f} %")
print(f"Nominal exhaust outlet       : {final_nominal['T_ex_out']:.4f} K")
print(f"Nominal condenser temperature: {final_nominal['T_cond']:.4f} K")
print(f"Nominal condenser pressure   : {final_nominal['P_cond']:.4f} kPa")
print(f"Nominal energy error         : {final_nominal['energy_error']:.3e} kW")

print("\nModel run complete.")

# ============================================================
# 19. WEI TREND VALIDATION — LOCKED CALIBRATED MODEL
# ============================================================
# These are trend checks, not additional calibration. The calibrated
# UA values remain fixed while one operating variable is changed at a time.

print("\n" + "=" * 100)
print("WEI TREND VALIDATION — LOCKED CALIBRATED PARAMETERS")
print("=" * 100)

# Save nominal conditions
_saved_T_ex_in = T_ex_in
_saved_m_dot_ex = m_dot_ex
_saved_T_ambient = T_ambient


def run_with_conditions(T_ex=None, m_ex=None, T_amb=None, m_air=m_air_ref):
    global T_ex_in, m_dot_ex, T_ambient
    if T_ex is not None:
        T_ex_in = T_ex
    if m_ex is not None:
        m_dot_ex = m_ex
    if T_amb is not None:
        T_ambient = T_amb
    return operating_point(m_air, UA_evap_final, UA_cond_final)

# --- Exhaust-temperature sweep ---
print("\nEXHAUST-TEMPERATURE TREND (m_ex = 5.70 kg/s, ambient = 279.15 K)")
print(f"{'T_ex,in(K)':>12}{'Wsystem(kW)':>15}{'eta_sys(%)':>14}{'T_ex,out(K)':>16}")
print("-" * 60)
for T in [610.0, 620.0, 630.0, 640.0, 650.0]:
    r = run_with_conditions(T_ex=T, m_ex=5.70, T_amb=279.15)
    if r is not None:
        print(f"{T:12.1f}{r['W_system']:15.2f}{r['eta_sys']*100:14.3f}{r['T_ex_out']:16.2f}")

# --- Exhaust-flow sweep ---
print("\nEXHAUST-MASS-FLOW TREND (T_ex,in = 650 K, ambient = 279.15 K)")
print(f"{'m_ex(kg/s)':>12}{'Wsystem(kW)':>15}{'eta_sys(%)':>14}{'T_ex,out(K)':>16}")
print("-" * 60)
for m in [4.4, 4.8, 5.2, 5.7, 6.0]:
    r = run_with_conditions(T_ex=650.0, m_ex=m, T_amb=279.15)
    if r is not None:
        print(f"{m:12.2f}{r['W_system']:15.2f}{r['eta_sys']*100:14.3f}{r['T_ex_out']:16.2f}")

# --- Ambient-temperature sweep ---
print("\nAMBIENT-TEMPERATURE TREND (T_ex,in = 650 K, m_ex = 5.70 kg/s)")
print(f"{'T_amb(C)':>12}{'Wsystem(kW)':>15}{'eta_sys(%)':>14}{'Tcond(C)':>14}")
print("-" * 60)
for T_C in [6.0, 15.0, 25.0, 35.0, 45.0, 67.0]:
    r = run_with_conditions(T_ex=650.0, m_ex=5.70, T_amb=T_C + 273.15)
    if r is not None:
        print(f"{T_C:12.1f}{r['W_system']:15.2f}{r['eta_sys']*100:14.3f}{r['T_cond']-273.15:14.2f}")

# Restore nominal conditions
T_ex_in = _saved_T_ex_in
m_dot_ex = _saved_m_dot_ex
T_ambient = _saved_T_ambient

print("\nTrend validation complete. Calibrated UAs were NOT changed.")


# ============================================================
# 20. FINAL PHYSICS / CONSISTENCY AUDIT
# ============================================================
# This section does NOT tune the model. It checks that the locked model
# remains physically admissible and computes component exergy destruction.


def exergy_audit(r):
    """Perform a consistent exergy audit of the ORC + heat exchangers.

    Boundary used here:
        hot exhaust in/out + ORC working fluid + cooling air in/out.

    The fan is deliberately OUTSIDE this exergy control volume because the
    model specifies fan electrical power but does not model fan pressure rise,
    air-side pressure exergy, or fan entropy generation.  Therefore fan power
    is treated as a parasitic electrical load in W_system, not as an exergy
    destruction term.

    All physical exergies are referenced to the dead state T0 = T_ambient.
    """
    T0 = T_ambient

    # Stream entropy changes for the constant-cp exhaust and cooling air.
    ds_exhaust = cp_ex * math.log(r["T_ex_out"] / T_ex_in)
    ds_air = cp_air * math.log(r["T_air_out"] / T0)

    # Component irreversibilities from entropy generation.
    I_pump = r["m_wf"] * T0 * (r["s2"] - r["s1"])
    I_evap = T0 * (
        r["m_wf"] * (s3 - r["s2"])
        + m_dot_ex * ds_exhaust
    )
    I_turbine = r["m_wf"] * T0 * (r["s4a"] - s3)
    I_condenser = T0 * (
        r["m_wf"] * (r["s1"] - r["s4a"])
        + r["m_air"] * ds_air
    )

    I_total_components = I_pump + I_evap + I_turbine + I_condenser

    # Physical exergy DECREASE of the exhaust stream.
    Ex_exhaust = r["Ex_exhaust"]

    # Cooling air enters at the dead-state temperature, so its inlet
    # physical exergy is zero. Its outlet physical exergy is therefore:
    Ex_air_out = r["m_air"] * cp_air * (
        (r["T_air_out"] - T0)
        - T0 * math.log(r["T_air_out"] / T0)
    )

    # Consistent ORC + heat-exchanger exergy balance:
    #
    #   Ex_exhaust,decrease
    #       = W_ORC,net + Ex_air,out + I_total
    #
    # The fan is NOT included here. W_fan is already subtracted separately
    # when calculating W_system. Without a fan pressure/entropy model it
    # cannot be assigned an independent exergy-destruction value.
    exergy_residual = Ex_exhaust - (
        r["Wnet"] + Ex_air_out + I_total_components
    )

    # Standard second-law efficiency for this boundary.
    # It uses gross ORC net power because the fan is outside the exergy CV.
    exergy_eff = r["Wnet"] / Ex_exhaust if Ex_exhaust > 0 else np.nan

    # System-level second-law indicator after the parasitic fan load.
    system_exergy_eff = (
        r["W_system"] / Ex_exhaust if Ex_exhaust > 0 else np.nan
    )

    return {
        "I_pump": I_pump,
        "I_evap": I_evap,
        "I_turbine": I_turbine,
        "I_condenser": I_condenser,
        "I_total_components": I_total_components,
        "Ex_exhaust": Ex_exhaust,
        "Ex_air_out": Ex_air_out,
        "exergy_eff": exergy_eff,
        "system_exergy_eff": system_exergy_eff,
        "exergy_residual": exergy_residual,
        "ds_exhaust": ds_exhaust,
        "ds_air": ds_air,
    }


def physical_checks(r):
    """Return named feasibility checks for one operating point."""
    checks = {
        "T_cond > T_ambient": r["T_cond"] > T_ambient,
        "T_cond < T_evap": r["T_cond"] < T_evap,
        "T_evap < T_critical": T_evap < Tc,
        "T_air_out > T_air_in": r["T_air_out"] > T_ambient,
        "T_air_out < T_cond": r["T_air_out"] < r["T_cond"],
        "T_ex_out < T_ex_in": r["T_ex_out"] < T_ex_in,
        "Q_evap > 0": r["Q_evap"] > 0,
        "Q_cond > 0": r["Q_cond"] > 0,
        "Wt > 0": r["Wt"] > 0,
        "Wsystem finite": np.isfinite(r["W_system"]),
        "ORC energy balance closed": abs(r["energy_error"]) < 1e-5,
        "Condenser HX closure": abs(r["condenser_residual"]) < max(1e-5, 1e-7 * r["Q_cond"]),
    }
    return checks


# Audit nominal calibrated point.
nominal_audit = exergy_audit(final_nominal)
nominal_checks = physical_checks(final_nominal)
nominal_checks["Exergy balance closed"] = abs(nominal_audit["exergy_residual"]) < 1e-5

print("\n" + "=" * 90)
print("FINAL PHYSICS / EXERGY AUDIT — LOCKED NOMINAL MODEL")
print("=" * 90)

print("\nPHYSICAL FEASIBILITY CHECKS")
for name, passed in nominal_checks.items():
    print(f"{'PASS' if passed else 'FAIL':>5} : {name}")

print("\nCOMPONENT EXERGY DESTRUCTION")
print(f"Pump                         : {nominal_audit['I_pump']:.3f} kW")
print(f"Evaporator                   : {nominal_audit['I_evap']:.3f} kW")
print(f"Turbine                      : {nominal_audit['I_turbine']:.3f} kW")
print(f"Condenser                    : {nominal_audit['I_condenser']:.3f} kW")
print(f"Total component destruction  : {nominal_audit['I_total_components']:.3f} kW")
print(f"Exhaust physical exergy      : {nominal_audit['Ex_exhaust']:.3f} kW")
print(f"Cooling-air outlet exergy     : {nominal_audit['Ex_air_out']:.3f} kW")
print(f"ORC exergy efficiency        : {nominal_audit['exergy_eff']*100:.3f} %")
print(f"System exergy indicator       : {nominal_audit['system_exergy_eff']*100:.3f} %")
print(f"Fan power (parasitic load)    : {final_nominal['W_fan']:.3f} kW")
print(f"Overall exergy residual       : {nominal_audit['exergy_residual']:.3e} kW")

# Verify all sampled final airflow points.
failed_points = []
for rr in final_results:
    cc = physical_checks(rr)
    if not all(cc.values()):
        failed_points.append((rr["m_air"], [k for k, v in cc.items() if not v]))

print("\nAIRFLOW-SWEEP PHYSICAL CHECK")
if not failed_points:
    print("PASS : all locked-model airflow points satisfy the physical checks.")
else:
    print("FAIL : some airflow points failed physical checks:")
    for m_air, failures in failed_points:
        print(f"  m_air = {m_air:.2f} kg/s -> {failures}")

print("\nModel audit complete. No calibration parameters were changed.")
