"""R5 reconciliation — the I4 regression test lives here.

v1 shipped without the IN_DRAIN guard; a `40→34` shed commit bounced
back to 40 the next tick because the estimator saw `physical=40` and
committed=34. These tests pin BOTH halves of the symmetric rule.
"""

from decision_gen.direction import Phase, phase_of, reconcile


# ---------- phase derivation ----------

def test_phase_ramp_up():
    assert phase_of(committed=5, physical=3) is Phase.RAMP_UP


def test_phase_in_drain():
    assert phase_of(committed=3, physical=5) is Phase.IN_DRAIN


def test_phase_settled():
    assert phase_of(committed=4, physical=4) is Phase.SETTLED


# ---------- I4 regression: shed must stay shed through drain ----------

def test_i4_shed_proposal_during_drain_snaps_to_committed():
    """committed=34 (just shed from 40), physical still 40 → IN_DRAIN.
    Estimator at current=40 proposes 40 (no rule fires, looks like
    scale-up from committed). Must snap to committed=34."""
    out, reason = reconcile(proposed=40, committed=34, phase=Phase.IN_DRAIN)
    assert out == 34
    assert reason.startswith("freeze-in-drain")


def test_i4_mirror_ramp_up_growth_snap():
    """committed=40 (just grew from 34), physical still 34 → RAMP_UP.
    A propose-below that is not a shed (no `shed_floor`, e.g. a step-up
    off the lagging ready count) must snap back to 40. Sheds: #20 below."""
    out, reason = reconcile(proposed=34, committed=40, phase=Phase.RAMP_UP)
    assert out == 40
    assert reason.startswith("freeze-ramp-up")


# ---------- authorized directions pass through ----------

def test_in_drain_further_shed_is_allowed():
    out, reason = reconcile(proposed=30, committed=34, phase=Phase.IN_DRAIN)
    assert out == 30 and reason == ""


def test_ramp_up_further_growth_is_allowed():
    out, reason = reconcile(proposed=45, committed=40, phase=Phase.RAMP_UP)
    assert out == 45 and reason == ""


def test_settled_passes_through_up_and_down():
    assert reconcile(45, 40, Phase.SETTLED) == (45, "")
    assert reconcile(35, 40, Phase.SETTLED) == (35, "")


def test_equal_proposal_always_passes():
    for p in (Phase.RAMP_UP, Phase.IN_DRAIN, Phase.SETTLED):
        assert reconcile(40, 40, p) == (40, "")


# ---------- #20: a gated shed may leave a stuck ramp ----------

def test_ramp_up_shed_stops_at_floor():
    """committed=10, ready=3 (7 Pending). A shed proposing 2 stops at
    the floor the caller passed (here the ready count)."""
    out, reason = reconcile(2, 10, Phase.RAMP_UP, shed_floor=3)
    assert out == 3
    assert reason.startswith("shed-in-ramp")


def test_ramp_up_shed_above_ready_count_passes_as_proposed():
    """A shed already above ready (e.g. clamped up to the CR min) is
    kept as proposed, not lowered to the floor."""
    assert reconcile(5, 10, Phase.RAMP_UP, shed_floor=3)[0] == 5


def test_ramp_up_non_shed_below_committed_still_freezes():
    """No floor = not a shed (a step-up off a lagging ready count):
    the freeze holds."""
    out, reason = reconcile(3, 10, Phase.RAMP_UP, shed_floor=None)
    assert out == 10 and reason.startswith("freeze-ramp-up")


def test_shed_floor_does_not_touch_drain_or_settled():
    assert reconcile(40, 34, Phase.IN_DRAIN, shed_floor=40)[0] == 34
    assert reconcile(35, 40, Phase.SETTLED, shed_floor=40) == (35, "")
