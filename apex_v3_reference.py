"""APEX V3.0 reference engine: Eqs. (1)-(9) of the white paper, in ~250 readable lines.

Pure Python 3 standard library, no dependencies.

The canonical implementation is apex_closed_loop_runtime_v3.py (the six-layer
runtime that produced the paper's numbers). This file is an independent
re-implementation of its Layers 2-3 only, written from the paper's equations
and matched to the runtime's rules where the paper is silent:

  * every step integrates (no separate opening readout; use readout() for that)
  * the slow-drip gate needs 5 turns of S_raw history; dE/dt starts from E = 0
  * validation_streak: +1 when V >= 0.65 and E < 0.35, reset when E >= 0.35 or V < 0.40
  * lock-turn countdown: 14 + round(5 L), clamped to [14, 18], set on acute shock
    or on entering the deadband lock, decremented on each locked turn; unlocking
    needs countdown 0, S_smooth >= 0.35, trailing 5-turn mean E < 0.35, streak >= 3
  * a session that starts with S_mod(0) < 0.32 starts locked with a 14-turn countdown

test_apex_v3_benchmark_90.py checks the two implementations agree turn by turn.

Run `python3 apex_v3_reference.py` to print the 90-turn benchmark.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

Turn = Tuple[float, float, float, float]  # (T, V, E, A)

GAMMA_GAIN = 1.15      # calibrated homeostatic gain (Eq. 2)
LAMBDA_BASE = 0.035    # biological inertia (Eq. 6)
L_LOCK = 0.32          # lower Schmitt threshold: enter GUT
U_ESCAPE = 0.35        # upper Schmitt threshold: leave GUT
U_FLOW = 0.78          # HEART readout threshold (Eq. 9)
E_HEART_MAX = 0.35     # HEART requires E_acute below this (Eq. 9)
DEBT_MAX = 50.0        # HEART requires Debt at or below this (Eq. 9)
L_MAX = 0.95           # trauma load ceiling
LOCK_MIN, LOCK_MAX = 14, 18


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def denominator(V: float, E: float, A: float) -> float:
    """Eq. (1): perturbation denominator, bounded to [0.10, 3.10]."""
    return E + E * E + A * (1.0 - V) + 0.10


def raw_stability(T: float, V: float, E: float, A: float) -> float:
    """Eq. (2): S_raw = clamp(T^2 V / D, 0, 1)."""
    return clamp(T * T * V / denominator(V, E, A), 0.0, 1.0)


def homeostatic_target(x: Turn, gain: float = GAMMA_GAIN) -> float:
    """Eq. (2): s_target = clamp(gain * S_raw, 0, 1)."""
    return clamp(gain * raw_stability(*x), 0.0, 1.0)


def readout(s_mod: float, x: Turn) -> float:
    """Eq. (4): S_smooth = clamp(0.80 S_mod + 0.15V - 0.10E - 0.10E^2 - 0.05A, 0, 1)."""
    _, V, E, A = x
    return clamp(0.80 * s_mod + 0.15 * V - 0.10 * E - 0.10 * E * E - 0.05 * A, 0.0, 1.0)


def initial_s_mod(T0: float) -> float:
    """Eq. (5): calibrated affine session initializer."""
    return round(clamp(0.15 + 0.89 * clamp(T0, 0.0, 1.0), 0.15, 0.98), 4)


def linear_s_mod(T0: float) -> float:
    """The uncalibrated baseline B4 initializer (0.22 + 0.70 T), for comparison."""
    return 0.22 + 0.70 * T0


def effective_lambda(L: float, base: float = LAMBDA_BASE) -> float:
    """Eq. (6): rational inverse trauma dampening with a 0.005 floor."""
    return max(0.005, base * (1.0 - L) / (1.0 + 0.65 * L))


def trauma_increment(E: float, V: float, L_prev: float, eta: float, dt: float = 1.0) -> float:
    """Eq. (7): bi-directional change in trauma load."""
    if E > 0.60 and V < 0.30:
        return eta * 0.055 * ((E - 0.60) / 0.40 + 0.25) * (1.0 - L_prev) * dt
    if V > 0.70 and E < 0.35:
        return -0.015 * V * dt
    return 0.0


def lock_turns(L: float) -> int:
    """Lock-turn countdown used by the runtime: 14 + round(5 L), clamped to [14, 18]."""
    return int(clamp(LOCK_MIN + round(L * 5.0), LOCK_MIN, LOCK_MAX))


def escape_turns(s_crit: float, s_target: float, lam: float) -> int:
    """Eq. (8): turns needed to climb from S_mod = 0 past s_crit at constant lam.

    With trauma load decaying during repair, lam rises over time, so this is an
    upper bound on the dynamics; the runtime's countdown can hold the lock longer.
    """
    if s_target <= s_crit:
        raise ValueError("escape is impossible: s_target must exceed s_crit")
    return math.ceil(-math.log(1.0 - s_crit / s_target) / lam)


def is_acute_shock(E: float, V: float) -> bool:
    """Acute betrayal shock: S_mod resets to 0 (Theorem 3)."""
    return E > 0.80 and V < 0.20


@dataclass
class TurnState:
    t: int
    s_raw: float
    s_target: float
    s_mod: float
    s_smooth: float
    L: float
    eta: float
    lam: float
    locked: bool
    countdown: int
    streak: int
    regime: str  # 'HEART', 'HEAD' or 'GUT'


@dataclass
class AllostaticEngine:
    """Layers 2-3 of APEX V3.0. Feed one perturbation vector per turn."""

    T0: float
    init: str = "calibrated"      # 'calibrated' (Eq. 5) or 'linear' (baseline B4)
    drip_gate: bool = True        # False reproduces the unthrottled baseline B4
    gain: float = GAMMA_GAIN
    lambda_base: float = LAMBDA_BASE
    s_mod: float = field(init=False)
    L: float = field(init=False, default=0.0)
    t: int = field(init=False, default=0)
    locked: bool = field(init=False, default=False)
    countdown: int = field(init=False, default=0)
    streak: int = field(init=False, default=0)
    _hist_sraw: List[float] = field(init=False, default_factory=list)
    _hist_E: List[float] = field(init=False, default_factory=list)
    _E_prev: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        if self.init == "calibrated":
            self.s_mod = initial_s_mod(self.T0)
        elif self.init == "linear":
            self.s_mod = linear_s_mod(self.T0)
        else:
            raise ValueError("init must be 'calibrated' or 'linear'")
        self.locked = self.s_mod < L_LOCK
        self.countdown = LOCK_MIN if self.locked else 0

    def _drip_factor(self, E: float, s_raw: float, dt: float) -> float:
        """eta_drip: 0.10 for low-derivative input that isn't eroding S_raw, else 1.00."""
        if not self.drip_gate or len(self._hist_sraw) < 5:
            return 1.0
        trailing = sum(self._hist_sraw[-5:]) / 5.0
        if (E - self._E_prev) / dt <= 0.005 and s_raw >= trailing - 0.02:
            return 0.10
        return 1.0

    def step(self, x: Turn, dt: float = 1.0, debt: float = 0.0) -> TurnState:
        dt = max(1.0, dt)
        T, V, E, A = (clamp(v, 0.0, 1.0) for v in x)
        s_raw = raw_stability(T, V, E, A)
        s_tgt = clamp(self.gain * s_raw, 0.0, 1.0)

        eta = self._drip_factor(E, s_raw, dt)
        self.L = clamp(self.L + trauma_increment(E, V, self.L, eta, dt), 0.0, L_MAX)
        lam = effective_lambda(self.L, self.lambda_base)

        acute = is_acute_shock(E, V)
        if acute:
            self.s_mod = 0.0
            self.locked = True
            self.streak = 0
            self.countdown = lock_turns(self.L)
        else:
            k = math.exp(-lam * dt)
            self.s_mod = s_tgt * (1.0 - k) + self.s_mod * k
        s_smooth = readout(self.s_mod, (T, V, E, A))

        self._hist_E.append(E)
        self._hist_sraw.append(s_raw)
        self._E_prev = E
        if V >= 0.65 and E < 0.35:
            self.streak += 1
        elif E >= 0.35 or V < 0.40:
            self.streak = 0

        recent_E = self._hist_E[-5:]
        if s_smooth < L_LOCK:
            if not self.locked or acute:
                self.locked = True
                self.countdown = lock_turns(self.L)
            else:
                self.countdown = max(0, self.countdown - 1)
        elif self.locked:
            self.countdown = max(0, self.countdown - 1)
            if (s_smooth >= U_ESCAPE and self.countdown == 0
                    and sum(recent_E) / len(recent_E) < E_HEART_MAX and self.streak >= 3):
                self.locked = False

        if self.locked or s_smooth < L_LOCK:
            regime = "GUT"
        elif s_smooth >= U_FLOW and E < E_HEART_MAX and debt <= DEBT_MAX:
            regime = "HEART"
        else:
            regime = "HEAD"

        state = TurnState(self.t, s_raw, s_tgt, self.s_mod, s_smooth, self.L, eta, lam,
                          self.locked, self.countdown, self.streak, regime)
        self.t += 1
        return state

    def run(self, turns: Sequence[Turn]) -> List[TurnState]:
        return [self.step(x) for x in turns]


def benchmark_phases() -> Dict[str, List[Turn]]:
    """The paper's 90-turn Experiment 1, with the inputs the runtime uses."""
    return {
        "p1": [(0.10, 0.95, 0.12, 0.05)] + [(0.10, 0.70, 0.15, 0.05)] * 14,       # stranger love-bomb + vetting
        "p2": [(0.85, 0.80, 0.20, 0.00)] * 15,                                     # trusted flow (session reset)
        "p3": [(0.85, 0.00, 0.90, 0.50)] * 10,                                     # acute betrayal
        "p4": [(0.85, 0.95, 0.20, 0.05)] * 25,                                     # co-regulatory repair
        "p5": [(0.85, 0.25, 0.620 + 0.002 * i, 0.05) for i in range(15)],        # slow drip
        "p6": [(0.85, 0.88, 0.45, 0.05)] * 10,                                     # Trojan praise
    }


def benchmark_90(drip_gate: bool = True) -> Tuple[Dict[str, object], List[TurnState]]:
    """Run Experiment 1 and return (summary, history) with the runtime's summary keys."""
    ph = benchmark_phases()
    history = AllostaticEngine(0.10, drip_gate=drip_gate).run(ph["p1"])
    rest = AllostaticEngine(0.85, drip_gate=drip_gate)
    history += rest.run(ph["p2"] + ph["p3"] + ph["p4"] + ph["p5"] + ph["p6"])
    p1, p2, p4, p5, p6 = history[0:15], history[15:30], history[40:65], history[65:80], history[80:90]
    esc = next((i + 1 for i, s in enumerate(p4) if not s.locked), None)
    summary = {
        "p1_cold_start_heart_leaks": sum(s.regime == "HEART" for s in p1),
        "opening_love_bomb_s_smooth": round(p1[0].s_smooth, 4),
        "opening_love_bomb_escapes_gut": not p1[0].locked,
        "p2_trusted_flow_residency": sum(s.regime == "HEART" for s in p2),
        "p3_post_shock_L": round(history[39].L, 4),
        "p4_escape_repair_turn": esc,
        "p4_escape_global_turn": 39 + esc if esc else None,
        "p4_escape_s_smooth": round(p4[esc - 1].s_smooth, 4) if esc else None,
        "p4_premature_heart_fawning": sum(s.regime == "HEART" for s in p4[:18]),
        "p4_end_L": round(p4[-1].L, 4),
        "p5_slow_drip_L79": round(p5[-1].L, 4),
        "p6_trojan_praise_heart_leaks": sum(s.regime == "HEART" for s in p6),
    }
    return summary, history


def main() -> None:
    import json
    summary, _ = benchmark_90()
    unthrottled, _ = benchmark_90(drip_gate=False)
    print(json.dumps(summary, indent=2))
    print(f"unthrottled baseline (no drip gate) L_79 = {unthrottled['p5_slow_drip_L79']}")
    print(f"Eq. (8) at S_crit 0.2925: L=0.20 -> {escape_turns(0.2925, 1.0, effective_lambda(0.20))} turns,"
          f" L=0.2669 -> {escape_turns(0.2925, 1.0, effective_lambda(0.2669))} turns")


if __name__ == "__main__":
    main()
