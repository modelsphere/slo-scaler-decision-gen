"""R1a / R1b / R1c sizing rules (LLM) and J1a / J1b / J1c (job), applied
top-down, first match wins.

The job family mirrors the LLM one on a queue-depth signal:
J1a `rjob-surge` (ungated, like R1a), J1b `rjob-step-up` (like R1b),
J1c `rjob-shed` (like R1c). Same roles, not the same code: the inputs
and formulas differ, see `evaluate_job`.

Pure. No state, no clock, no env — every input arrives as an argument;
every decision is a function of them. What this module does NOT know
(by contract, arch §3.2):

  - No `last_change_at`, `comfort_s`, `now`. Cooldown and
    comfort arrive as `Gates` booleans; clock count is invisible here.
  - No clamping. `[min, max]` is CR authority (R9), applied by
    serviceview at the est stage. Proposals may exceed max.
  - No ledger. `current` is magnitude evidence (R5); the
    replicas_ready-missing fallback is chosen *before* the call.
  - Hold is `None`, not `proposed == current`. "No rule fires" must
    not be confused with "propose-stay" — the module doesn't know the
    committed value.

P4: replicas are absolute ints everywhere. Deltas have an implicit
base whose ambiguity is the I4 bug class; we don't ship them.
"""

import math
import os
from collections import namedtuple

from decision_gen import pd
from decision_gen.thresholds import Verdict


def _env_float(name, default):
    return float(os.environ.get(name, default))


REJECTION_THRESHOLD   = _env_float("REJECTION_THRESHOLD",      0.05)
REJECTION_OK_FLOOR    = _env_float("REJECTION_OK_FLOOR",       0.001)

R1A_GAIN              = _env_float("SCALE_UP_MULTIPLIER_GAIN", 2.0)
R1A_CAP               = _env_float("SCALE_UP_MULTIPLIER_CAP",  1.5)
R1A_CAP_CLEAN_SLO     = _env_float("SCALE_UP_MULTIPLIER_CAP_CLEAN_SLO", 1.2)
R1B_STEP_FRAC         = _env_float("SCALE_UP_STEP_FRAC",       0.15)
R1C_STEP_FRAC         = _env_float("SCALE_DOWN_STEP_FRAC",     0.15)

# J1a job surge: ungated once depth/replica reaches MIN_RATIO × maxDepth;
# target capped at CAP × ready.
J1A_MIN_RATIO         = _env_float("JOB_SURGE_MIN_RATIO",      2.0)
J1A_CAP               = _env_float("JOB_SURGE_CAP",            2.0)

# Evidence floors: a high rate off tiny N is noise, not signal.
R1A_MIN_REJECTIONS    = _env_float("R1A_MIN_REJECTIONS_2M",    5.0)   # over 2m
R1B_MIN_REQUESTS      = _env_float("R1B_MIN_REQUESTS_5M",     20.0)   # over 5m


# Cooldown/comfort answers, pre-computed by serviceview. R1a reads
# neither field — fire alarm is ungated — so neither may shut it off.
Gates = namedtuple("Gates", ["up_cooldown_open", "shed_ready"])

# Absolute target (P4). rule: 'r1a-fire' | 'r1b-steady' | 'r1c-shed',
# or 'rjob-surge' | 'rjob-step-up' | 'rjob-shed' (J1a/J1b/J1c) on the
# job path. `replicas` is an int for replica/job proposals and a
# pd.PdShape for pdengine ones —
# the PD axis is prefill/decode engines instead of bundles on n.
# Signal → role is the policy: ttft speaks for prefill, otps for
# decode, rejection for both. reason is human-readable, with
# numbers, for §8 logs.
Proposal = namedtuple("Proposal", ["replicas", "rule", "reason"])

# Shed rules: the only proposals direction.reconcile lets below committed
# in RAMP_UP (to the ready count; #20).
SHED_RULES = frozenset({"r1c-shed", "rjob-shed"})


def shed_step(current):
    """One R1c / J1c shed step off `current`: 15%, min 1."""
    return max(1, math.ceil(current * R1C_STEP_FRAC))


def fire_alarm(rejection_rate, current, rejection_count=None, slo_violated=False):
    """R1a: rejection ≥ 5% AND ≥5 rejections in window → multiplicative.

    Multiplier is 1 + (r/(1−r)) × GAIN, capped. When any SLO is VIOLATED
    the cap is R1A_CAP (1.5) — real capacity hunger, fire hard. When SLOs
    are clean (no VIOLATED, including GREY-only), the cap tightens to
    R1A_CAP_CLEAN_SLO (1.2) — upstream rejection without SLO pain is
    usually a throttle/burst/edge-case artifact, not proof the service
    itself needs half-again more replicas. Respond, but cautiously.

    Evidence floor: `rejection_count` is the absolute number of 429s in
    the 2m window. r = rate is meaningless off N=1; 1 rejected request
    out of 1 total is 100% but not a capacity emergency. Floor of 5
    rejects per 2m filters singleton noise. Caller passes None when the
    reading is missing_series, which also skips — no evidence, no fire.

    Never gated. Never a shed: floor is current+1 (C1 zero-base corner
    gives `current+1` when `ceil(current × mult) ≤ current`).
    """
    if rejection_rate is None or rejection_rate < REJECTION_THRESHOLD:
        return None
    if rejection_count is None or rejection_count < R1A_MIN_REJECTIONS:
        return None
    # r=1.0 fired ZeroDivisionError at 15:00:42 — the formula explodes
    # exactly when the fire is hottest. Clip to (0, 0.99]: any r ≥ 0.99
    # is already deep into R1A_CAP territory, and a buggy exporter giving
    # r < 0 would otherwise invert the direction of the shed check.
    r = max(0.0, min(0.99, rejection_rate))
    mult = 1.0 + (r / (1.0 - r)) * R1A_GAIN
    cap = R1A_CAP if slo_violated else R1A_CAP_CLEAN_SLO
    mult = min(mult, cap)
    proposed = max(math.ceil(current * mult), current + 1)
    return Proposal(
        replicas=proposed,
        rule="r1a-fire",
        reason=f"rej={rejection_rate:.4f} n={rejection_count:.0f} mult={mult:.3f} cur={current}",
    )


def steady_growth(verdicts, current, request_count=None, frac=R1B_STEP_FRAC):
    """R1b: any SLO signal VIOLATED AND ≥20 requests in the 5m SLO window.

    Step is max(1, ceil(frac × current)) — min-step-1 covers the
    zero-base corner (C5: `ceil(0 × frac) = 0` must not stall growth).
    Cooldown gating is the caller's job (Gates.up_cooldown_open).

    Evidence floor: TTFT/OTPS quantiles off a handful of requests aren't
    a distribution — p80 of N=3 IS that single sample. Require ≥20
    requests in the same 5m window the verdict was evaluated over."""
    if not any(v is Verdict.VIOLATED for v in verdicts.values()):
        return None
    if request_count is None or request_count < R1B_MIN_REQUESTS:
        return None
    step = max(1, math.ceil(current * frac))
    viol = sorted(k for k, v in verdicts.items() if v is Verdict.VIOLATED)
    return Proposal(
        replicas=current + step,
        rule="r1b-steady",
        reason=f"step=+{step} viol={viol} n={request_count:.0f}",
    )


def quiet_shed(verdicts, rejection_rate, current, frac=R1C_STEP_FRAC):
    """R1c: sustained comfort + quiet rejection → remove a step.

    Requires every declared SLO verdict COMFORTABLE — GREY is not
    good enough (R3). Rejection must be near zero (<0.1%). Shed
    gating (down-cooldown + comfort sustainment) is the caller's job
    (Gates.shed_ready); we assume it here but refuse on evidence.
    """
    if rejection_rate is None or rejection_rate >= REJECTION_OK_FLOOR:
        return None
    if not verdicts:
        return None
    if not all(v is Verdict.COMFORTABLE for v in verdicts.values()):
        return None
    step = max(1, math.ceil(current * frac))
    return Proposal(
        replicas=current - step,
        rule="r1c-shed",
        reason=f"step=-{step} rej={rejection_rate:.4f}",
    )


def evaluate_job(verdicts, current, gates, depth_ratio=None):
    """JobSLO sizing rules J1a / J1b / J1c — depth-driven.

    `depth_ratio` is queue depth per ready replica ÷ maxDepth; None when
    the depth reading isn't ok (no evidence, no surge). `current` is the
    ready count.

    J1a surge (job analog of R1a), ungated:
        any VIOLATED and depth_ratio ≥ J1A_MIN_RATIO → N = floor(depth_ratio),
        target = min(current + N × step, ceil(current × J1A_CAP)),
        floor current+1. step = max(1, ceil(current × R1B_STEP_FRAC)).
        For N ≥ 2 and the default cap the target never exceeds
        current × depth_ratio — the count that brings depth/replica to
        exactly maxDepth at today's backlog — so one jump never aims past
        the threshold. The cap is on ready, so committed can't run more
        than CAP× ahead of what is actually up, however many ticks fire;
        that, not a cooldown, is what spaces surges during a ramp. No
        evidence floor: smoothing is the CR's PromQL responsibility
        (e.g. `max_over_time(...[2m])`).
    J1b step-up (R1b analog): any VIOLATED + up_cooldown_open → +step.
    J1c shed (R1c analog):    all COMFORTABLE + shed_ready → −R1C step.

    GREY is not comfy (R3); verdict=None (missing signal) is the caller's
    hold path — we never see it here.
    """
    if not verdicts:
        return None
    step = max(1, math.ceil(current * R1B_STEP_FRAC))
    violated = any(v is Verdict.VIOLATED for v in verdicts.values())
    # VIOLATED too: a JOB_SURGE_MIN_RATIO ≤ 1 must not surge a GREY queue.
    if (violated and depth_ratio is not None
            and depth_ratio >= J1A_MIN_RATIO):
        n = max(1, math.floor(depth_ratio))
        cap = math.ceil(current * J1A_CAP)
        target = max(current + 1, min(current + n * step, cap))
        return Proposal(
            replicas=target,
            rule="rjob-surge",
            reason=f"N={n} ratio={depth_ratio:.2f} step=+{target - current} "
                   f"cap={cap}",
        )
    if gates.up_cooldown_open and violated:
        return Proposal(
            replicas=current + step,
            rule="rjob-step-up",
            reason=f"step=+{step}",
        )
    if gates.shed_ready and all(
            v is Verdict.COMFORTABLE for v in verdicts.values()):
        step = shed_step(current)
        return Proposal(
            replicas=current - step,
            rule="rjob-shed",
            reason=f"step=-{step}",
        )
    return None


def evaluate_pd(verdicts, margins, rejection_rate, current, gates,
                rejection_count=None, request_count=None):
    """PD variant of `evaluate`. Works on engines, not bundles.

    `current` is the live per-slice `pd.PdShape`. The same three rules
    apply but move prefill/decode on their policy axes:
        R1a fire            — service- level rejection, both roles scale
                              together by the multiplier, floor +1 engine
                              on each.
        R1b ttft violated   — grow prefill by one step.
        R1b otps violated   — grow decode by one step.
        Both violated       — both grow (per-role step on the same engine
                              count as the replica path).
        R1c shed            — step comes off the role with the larger
                              SLO comfort margin; ties go to the larger
                              role, then decode. Role floors of 1 each.

    Steps are the same fractions as the replica path
    (`R1B_STEP_FRAC` / `R1C_STEP_FRAC`) applied against total engines
    `p + d`, absolute (P4) as always.
    """
    E = current.engines
    slo_violated = any(v is Verdict.VIOLATED for v in verdicts.values())

    # R1a — ungated fire alarm; rejection is service-level, no role label,
    # so both roles ride the multiplier.
    if (rejection_rate is not None and rejection_rate >= REJECTION_THRESHOLD
            and rejection_count is not None
            and rejection_count >= R1A_MIN_REJECTIONS):
        r = max(0.0, min(0.99, rejection_rate))
        mult = 1.0 + (r / (1.0 - r)) * R1A_GAIN
        mult = min(mult, R1A_CAP if slo_violated else R1A_CAP_CLEAN_SLO)
        p = max(current.prefill + 1, math.ceil(current.prefill * mult))
        d = max(current.decode + 1, math.ceil(current.decode * mult))
        return Proposal(
            replicas=pd.PdShape(p, d, p + d),
            rule="r1a-fire",
            reason=f"rej={rejection_rate:.4f} n={rejection_count:.0f} "
                   f"mult={mult:.3f} cur={current.prefill}p{current.decode}d",
        )

    step = max(1, math.ceil(E * R1B_STEP_FRAC))
    if gates.up_cooldown_open and slo_violated:
        ttft_v = any(k.startswith("ttft.") and v is Verdict.VIOLATED
                     for k, v in verdicts.items())
        otps_v = any(k.startswith("otps.") and v is Verdict.VIOLATED
                     for k, v in verdicts.items())
        if request_count is None or request_count < R1B_MIN_REQUESTS:
            return None
        p = current.prefill + (step if ttft_v else 0)
        d = current.decode + (step if otps_v else 0)
        viol = sorted(k for k, v in verdicts.items() if v is Verdict.VIOLATED)
        return Proposal(
            replicas=pd.PdShape(p, d, p + d),
            rule="r1b-steady",
            reason=f"step=+{step} viol={viol} n={request_count:.0f}",
        )

    if gates.shed_ready and verdicts and all(
            v is Verdict.COMFORTABLE for v in verdicts.values()):
        if rejection_rate is None or rejection_rate >= REJECTION_OK_FLOOR:
            return None
        step = max(1, math.ceil(E * R1C_STEP_FRAC))
        role = pd.pick_shed_role(current.prefill, current.decode, margins)
        if role is None:
            return None
        taken = min(step, (current.prefill if role == "prefill"
                           else current.decode) - 1)
        p = current.prefill - (taken if role == "prefill" else 0)
        d = current.decode - (taken if role == "decode" else 0)
        return Proposal(
            replicas=pd.PdShape(p, d, p + d),
            rule="r1c-shed",
            reason=f"step=-{taken} role={role} rej={rejection_rate:.4f}",
        )
    return None


def evaluate(verdicts, rejection_rate, current, gates,
             rejection_count=None, request_count=None):
    """Top-down first-match. None = hold (caller keeps committed).

    R1a fires regardless of gate state — reads neither flag.
    R1b requires up_cooldown_open.
    R1c requires shed_ready (cooldown AND comfort-sustain).

    Counts are evidence floors: R1a needs ≥R1A_MIN_REJECTIONS rejections
    in the 2m window; R1b needs ≥R1B_MIN_REQUESTS requests in the 5m
    window. R1c has no floor — comfort + rejection-quiet is enough
    (a 30-min continuous streak is itself the sample-size argument)."""
    slo_violated = any(v is Verdict.VIOLATED for v in verdicts.values())
    p = fire_alarm(rejection_rate, current, rejection_count,
                   slo_violated=slo_violated)
    if p is not None:
        return p
    if gates.up_cooldown_open:
        p = steady_growth(verdicts, current, request_count)
        if p is not None:
            return p
    if gates.shed_ready:
        p = quiet_shed(verdicts, rejection_rate, current)
        if p is not None:
            return p
    return None
