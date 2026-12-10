"""JobSLO (queue-driven) tick behavior: verdict algebra, step rules,
comfort streak, holds, planner participation.

Both sides of every threshold — see the feedback-tests-domain-semantics
memory note. Thresholds under test:
  VIOLATED if depth/replica > maxDepth
  COMFORTABLE if depth/replica < maxDepth × SLO_HEADROOM (0.5)
  GREY between
"""

import pytest

from decision_gen.controller import Controller
from decision_gen.k8s_state import Placement
from decision_gen.serviceview import (
    COMFORT_SUSTAIN_S,
    DOWN_COOLDOWN_S,
    UP_COOLDOWN_S,
    ServiceView,
)
from decision_gen.signals import Reading
from decision_gen.thresholds import Verdict
from decision_gen.triggers import evaluate_job, Gates


# ---------- helpers ----------

def _placement(pool="NVIDIA-H100-80GB-HBM3", gpr=1, spec_replicas=2):
    return Placement(
        namespace="ns", name="svc", kind="deployment",
        pool=pool, gpus_per_replica=gpr,
        workload_name="svc", spec_replicas=spec_replicas,
    )


def _signals_with(fake_signals, ns, svc, depth, replicas=2):
    fake_signals.set_replicas_ready(replicas)
    fake_signals.set_queue_depth(ns, svc, depth)


def _controller_with_job(fake_slo, fake_k8s, fake_signals, clock, cr_spec):
    """Wire a Controller whose job-store carries `cr_spec` for ns/svc."""
    from conftest import FakeSLOStore
    fake_slo_job = FakeSLOStore(specs={("ns", "svc"): cr_spec},
                                plural="jobslorequirements")
    return Controller(
        slo=fake_slo, k8s=fake_k8s, signals=fake_signals,
        clock=clock, slo_job=fake_slo_job, tick_seconds=60,
    )


# ---------- verdict algebra (both sides) ----------

class TestJobVerdicts:
    """_job_verdicts: classify depth/replica vs maxDepth."""

    def _classify(self, cr_spec, depth, physical=2):
        view = ServiceView("ns", "svc")
        readings = {"queue_depth": Reading(depth, "ok")}
        verdicts, missing = ServiceView._job_verdicts(readings, cr_spec, physical)
        return verdicts["queue"]["depth"], missing

    def test_violated_when_above_maxdepth(self, job_cr_spec):
        # per_replica = 12/2 = 6 > 5
        v, missing = self._classify(job_cr_spec, depth=12, physical=2)
        assert v is Verdict.VIOLATED
        assert missing == []

    def test_violated_strict_above_maxdepth_at_boundary(self, job_cr_spec):
        # depth=11 → per=5.5 > 5 → violated (strict: exactly 5 is NOT comfort)
        v, _ = self._classify(job_cr_spec, depth=11, physical=2)
        assert v is Verdict.VIOLATED

    def test_grey_at_exactly_maxdepth(self, job_cr_spec):
        # depth=10 → per=5 = threshold → GREY (strict comparisons)
        v, _ = self._classify(job_cr_spec, depth=10, physical=2)
        assert v is Verdict.GREY

    def test_grey_between_headroom_and_maxdepth(self, job_cr_spec):
        # per=3 is in (2.5, 5) → GREY. Blocks shed; doesn't fire up.
        v, _ = self._classify(job_cr_spec, depth=6, physical=2)
        assert v is Verdict.GREY

    def test_comfortable_below_headroom(self, job_cr_spec):
        # per=1 < 2.5 → COMFORTABLE.
        v, _ = self._classify(job_cr_spec, depth=2, physical=2)
        assert v is Verdict.COMFORTABLE

    def test_comfortable_at_zero_depth(self, job_cr_spec):
        # The canonical `or vector(0)` shape: reading is 0, state ok → comfy.
        v, _ = self._classify(job_cr_spec, depth=0, physical=2)
        assert v is Verdict.COMFORTABLE

    def test_no_traffic_reading_counts_as_comfortable(self, job_cr_spec):
        # NaN histogram read — deepest possible comfort.
        view = ServiceView("ns", "svc")
        readings = {"queue_depth": Reading(None, "no_traffic")}
        verdicts, missing = ServiceView._job_verdicts(readings, job_cr_spec, 2)
        assert verdicts["queue"]["depth"] is Verdict.COMFORTABLE
        assert missing == []

    def test_missing_series_produces_hold(self, job_cr_spec):
        # Prom 0 rows / error / bad shape → hold, reset comfort.
        readings = {"queue_depth": Reading(None, "missing_series")}
        verdicts, missing = ServiceView._job_verdicts(readings, job_cr_spec, 2)
        assert verdicts["queue"]["depth"] is None
        assert missing == ["queue.depth:missing_series"]

    def test_unconfigured_maxdepth_produces_hold(self):
        # maxDepth=0/None would make comparison meaningless → hold.
        cr = {"serviceId": "svc", "queue": {"maxDepth": 0, "promql": "x"}}
        readings = {"queue_depth": Reading(0, "ok")}
        verdicts, missing = ServiceView._job_verdicts(readings, cr, 2)
        assert verdicts["queue"]["depth"] is None
        assert "queue.depth:unconfigured" in missing

    def test_no_queue_depth_reading_is_unconfigured(self, job_cr_spec):
        verdicts, missing = ServiceView._job_verdicts({}, job_cr_spec, 2)
        assert verdicts["queue"]["depth"] is None
        assert "queue.depth:unconfigured" in missing


# ---------- triggers (pure) ----------

class TestEvaluateJob:
    def test_fires_step_up_when_violated_and_cooldown_open(self):
        gates = Gates(up_cooldown_open=True, shed_ready=False)
        p = evaluate_job({"queue.depth": Verdict.VIOLATED}, current=4, gates=gates)
        assert p is not None
        assert p.rule == "rjob-step-up"
        assert p.replicas == 4 + max(1, int(4 * 0.15 + 0.999))  # ceil
        assert p.replicas == 5

    def test_step_up_blocked_when_cooldown_closed(self):
        gates = Gates(up_cooldown_open=False, shed_ready=False)
        p = evaluate_job({"queue.depth": Verdict.VIOLATED}, current=4, gates=gates)
        assert p is None

    def test_step_up_blocked_on_grey(self):
        gates = Gates(up_cooldown_open=True, shed_ready=False)
        p = evaluate_job({"queue.depth": Verdict.GREY}, current=4, gates=gates)
        assert p is None

    def test_step_up_single_replica_floor(self):
        # current=1, frac=0.15 → ceil(0.15)=1; max(1,...)=1
        gates = Gates(up_cooldown_open=True, shed_ready=False)
        p = evaluate_job({"queue.depth": Verdict.VIOLATED}, current=1, gates=gates)
        assert p.replicas == 2

    def test_shed_fires_when_comfortable_and_shed_ready(self):
        gates = Gates(up_cooldown_open=False, shed_ready=True)
        p = evaluate_job({"queue.depth": Verdict.COMFORTABLE}, current=4, gates=gates)
        assert p is not None
        assert p.rule == "rjob-shed"
        assert p.replicas == 3

    def test_shed_blocked_when_shed_not_ready(self):
        gates = Gates(up_cooldown_open=False, shed_ready=False)
        p = evaluate_job({"queue.depth": Verdict.COMFORTABLE}, current=4, gates=gates)
        assert p is None

    def test_shed_blocked_on_grey(self):
        gates = Gates(up_cooldown_open=False, shed_ready=True)
        p = evaluate_job({"queue.depth": Verdict.GREY}, current=4, gates=gates)
        assert p is None

    def test_no_verdicts_is_hold(self):
        gates = Gates(up_cooldown_open=True, shed_ready=True)
        assert evaluate_job({}, current=4, gates=gates) is None


class TestJobSurge:
    """J1a `rjob-surge`: N = floor(ratio) steps, ungated, target ≤ 2× ready.

    Both sides of each threshold: ratio 2 surges, 1.99 does not; the cap
    binds where N × step would pass 2× ready and not before.
    """

    VIOL = {"queue.depth": Verdict.VIOLATED}
    CLOSED = Gates(up_cooldown_open=False, shed_ready=False)

    @pytest.mark.parametrize("ready,ratio,want", [
        # ready, ratio,  target   (step = max(1, ceil(ready × 0.15)))
        (1,   2.0,  2),            # 1 + 2×1 = 3 → cap 2
        (1,   8.0,  2),
        (4,   2.0,  6),            # 4 + 2×1
        (4,   3.0,  7),
        (4,   5.0,  8),            # 4 + 5 = 9 → cap 8
        (10,  2.0, 14),            # 10 + 2×2
        (10,  3.0, 16),
        (10,  5.0, 20),            # 10 + 10 = 20 = cap
        (10,  8.0, 20),            # cap
        (40,  2.0, 52),            # 40 + 2×6
        (40,  5.0, 70),
        (40,  6.9, 76),            # floor → N=6, under cap
        (40,  8.0, 80),            # 40 + 48 → cap 80
    ])
    def test_target_table(self, ready, ratio, want):
        p = evaluate_job(self.VIOL, current=ready, gates=self.CLOSED,
                         depth_ratio=ratio)
        assert p.rule == "rjob-surge"
        assert p.replicas == want

    def test_fires_with_cooldown_closed(self):
        p = evaluate_job(self.VIOL, current=4, gates=self.CLOSED,
                         depth_ratio=2.0)
        assert p is not None and p.rule == "rjob-surge"

    def test_below_ratio_waits_for_cooldown(self):
        assert evaluate_job(self.VIOL, current=4, gates=self.CLOSED,
                            depth_ratio=1.99) is None
        p = evaluate_job(self.VIOL, current=4,
                         gates=Gates(up_cooldown_open=True, shed_ready=False),
                         depth_ratio=1.99)
        assert p.rule == "rjob-step-up" and p.replicas == 5

    def test_surge_wins_over_open_cooldown(self):
        p = evaluate_job(self.VIOL, current=10,
                         gates=Gates(up_cooldown_open=True, shed_ready=False),
                         depth_ratio=3.0)
        assert p.rule == "rjob-surge" and p.replicas == 16

    def test_no_ratio_no_surge(self):
        assert evaluate_job(self.VIOL, current=4, gates=self.CLOSED,
                            depth_ratio=None) is None

    def test_reason_names_n_and_cap(self):
        p = evaluate_job(self.VIOL, current=10, gates=self.CLOSED,
                         depth_ratio=8.0)
        assert p.reason == "N=8 ratio=8.00 step=+10 cap=20"

    @pytest.mark.parametrize("verdict", [Verdict.GREY, Verdict.COMFORTABLE])
    def test_low_min_ratio_never_surges_unviolated(self, monkeypatch, verdict):
        # JOB_SURGE_MIN_RATIO ≤ 1 reaches ratios that classify GREY or
        # COMFORTABLE (ratio 1.0 is exactly maxDepth: GREY).
        import decision_gen.triggers as triggers
        monkeypatch.setattr(triggers, "J1A_MIN_RATIO", 0.5)
        assert evaluate_job({"queue.depth": verdict}, current=4,
                            gates=self.CLOSED, depth_ratio=1.0) is None

    def test_cap_at_or_below_one_still_adds_one(self, monkeypatch):
        # JOB_SURGE_CAP=1 would cap the target at ready: a rule that
        # fires must still move the count.
        import decision_gen.triggers as triggers
        monkeypatch.setattr(triggers, "J1A_CAP", 1.0)
        p = evaluate_job(self.VIOL, current=10, gates=self.CLOSED,
                         depth_ratio=5.0)
        assert p.replicas == 11

    def test_never_aims_past_threshold(self):
        """One jump never targets more than ready × ratio — the count that
        brings depth/replica to exactly maxDepth at today's backlog — and
        never more than 2× ready."""
        for ready in range(1, 201):
            for tenths in range(20, 121):
                ratio = tenths / 10
                p = evaluate_job(self.VIOL, current=ready, gates=self.CLOSED,
                                 depth_ratio=ratio)
                assert ready < p.replicas <= 2 * ready, (ready, ratio)
                assert p.replicas <= ready * ratio, (ready, ratio)


class TestJobDepthRatio:
    def test_ratio_is_per_replica_over_maxdepth(self, job_cr_spec):
        r = ServiceView._job_depth_ratio(
            {"queue_depth": Reading(50, "ok")}, job_cr_spec, 2)
        assert r == 5.0                          # 50 / 2 / 5

    @pytest.mark.parametrize("reading", [
        Reading(None, "no_traffic"),
        Reading(None, "missing_series"),
    ])
    def test_not_ok_is_none(self, job_cr_spec, reading):
        assert ServiceView._job_depth_ratio(
            {"queue_depth": reading}, job_cr_spec, 2) is None

    def test_unconfigured_is_none(self, job_cr_spec):
        cr = dict(job_cr_spec, queue={"promql": "q"})
        assert ServiceView._job_depth_ratio(
            {"queue_depth": Reading(50, "ok")}, cr, 2) is None


# ---------- ServiceView end-to-end ----------

class TestJobView:
    def _tick(self, view, cr_spec, readings, physical, now):
        return view.step(readings, _placement(), cr_spec, physical, now,
                         kind="job")

    def test_seed_from_spec_replicas_and_clamp(self, job_cr_spec):
        view = ServiceView("ns", "svc")
        readings = {"queue_depth": Reading(0, "ok")}
        t = self._tick(view, job_cr_spec, readings, physical=2, now=100)
        assert view.committed == 2              # seeded from spec_replicas
        assert t.skip is False
        # Freshly-seeded clock + COMFORTABLE verdict ⇒ hold on down-cooldown.
        assert t.hold_reason.startswith("hold-cooldown-down")

    def test_fire_step_up_when_violated_and_cooldown_open(self, job_cr_spec):
        view = ServiceView("ns", "svc")
        # Pre-seed via a past commit so the up-cooldown clock is old.
        view.commit(2, now=0, cause="boot-seed")
        # depth=12 → per=6 > 5 → violated; gate open (0 was long ago)
        readings = {"queue_depth": Reading(12, "ok")}
        t = self._tick(view, job_cr_spec, readings, physical=2,
                       now=UP_COOLDOWN_S + 1)
        assert t.proposal is not None
        assert t.proposal.rule == "rjob-step-up"
        assert t.want == 3                       # 2 + ceil(2 × 0.15) = 2 + 1
        assert t.hold_reason == ""

    def test_step_up_clamped_at_cr_max(self, job_cr_spec):
        cr = dict(job_cr_spec)
        cr["maximumDeployment"] = {"type": "replica", "value": 2}
        view = ServiceView("ns", "svc")
        view.commit(2, now=0, cause="boot-seed")
        readings = {"queue_depth": Reading(50, "ok")}
        t = self._tick(view, cr, readings, physical=2, now=UP_COOLDOWN_S + 1)
        assert t.want == 2                       # clamped at max

    def test_hold_when_cooldown_closed(self, job_cr_spec):
        view = ServiceView("ns", "svc")
        view.commit(2, now=0, cause="boot-seed")
        readings = {"queue_depth": Reading(12, "ok")}
        t = self._tick(view, job_cr_spec, readings, physical=2, now=10)
        assert t.proposal is None
        assert t.want == 2
        assert t.hold_reason.startswith("hold-cooldown-up")

    def test_hold_when_signal_missing(self, job_cr_spec):
        view = ServiceView("ns", "svc")
        view.commit(2, now=0, cause="boot-seed")
        readings = {"queue_depth": Reading(None, "missing_series")}
        t = self._tick(view, job_cr_spec, readings, physical=2, now=UP_COOLDOWN_S + 1)
        assert t.proposal is None
        assert t.want == 2
        assert t.hold_reason.startswith("hold-missing-signal")
        assert "queue.depth:missing_series" in t.hold_reason

    def test_comfortable_accumulates_comfort_streak(self, job_cr_spec):
        view = ServiceView("ns", "svc")
        view.commit(2, now=0, cause="boot-seed")
        readings = {"queue_depth": Reading(0, "ok")}
        # Tick 1: comfortable arrives
        t1 = self._tick(view, job_cr_spec, readings, physical=2, now=100)
        assert view.comfort_s == 0
        # Tick 2: still comfortable → streak accumulates
        t2 = self._tick(view, job_cr_spec, readings, physical=2, now=200)
        assert view.comfort_s == 100

    def test_grey_resets_comfort_and_blocks_shed(self, job_cr_spec):
        """GREY verdicts reset the comfort streak (same as LLM) AND block
        the shed path even when shed_ready=True. Both sides of R3."""
        view = ServiceView("ns", "svc")
        view.commit(3, now=0, cause="boot-seed")
        # depth=9, physical=3 → per=3, in (2.5, 5) → GREY.
        readings = {"queue_depth": Reading(9, "ok")}
        t = self._tick(
            view, job_cr_spec, readings, physical=3,
            now=DOWN_COOLDOWN_S + COMFORT_SUSTAIN_S + 1000,
        )
        assert view.comfort_s is None
        assert t.proposal is None
        assert t.want == 3

    def test_physical_zero_skips_service_tick(self, job_cr_spec):
        """physical=0 = no-stats tick: skipped, state frozen, not fed to planner."""
        view = ServiceView("ns", "svc")
        view.commit(2, now=0, cause="boot-seed")
        readings = {"queue_depth": Reading(50, "ok")}
        t = self._tick(view, job_cr_spec, readings, physical=0, now=100)
        assert t.skip is True
        assert "hold-no-physical-data" in t.hold_reason
        assert view.committed == 2  # unchanged

    def test_physical_none_skips_service_tick(self, job_cr_spec):
        """physical=None (prom replicas_ready missing) → same skip path."""
        view = ServiceView("ns", "svc")
        view.commit(2, now=0, cause="boot-seed")
        readings = {"queue_depth": Reading(50, "ok")}
        t = self._tick(view, job_cr_spec, readings, physical=None, now=100)
        assert t.skip is True
        assert "hold-no-physical-data" in t.hold_reason
        assert view.committed == 2

    def test_shed_fires_after_full_comfort_streak(self, job_cr_spec):
        view = ServiceView("ns", "svc")
        view.commit(3, now=0, cause="boot-seed")
        # depth=0 → COMFORTABLE. Streak must run for COMFORT_SUSTAIN_S and
        # last_change_at must be ≥ DOWN_COOLDOWN_S.
        readings = {"queue_depth": Reading(0, "ok")}
        # Tick 1: accumulate comfort at t=DOWN_COOLDOWN_S (down cooldown done)
        _ = self._tick(view, job_cr_spec, readings, physical=3, now=DOWN_COOLDOWN_S)
        # Tick 2: after full COMFORT_SUSTAIN_S
        t = self._tick(
            view, job_cr_spec, readings, physical=3,
            now=DOWN_COOLDOWN_S + COMFORT_SUSTAIN_S,
        )
        assert t.proposal is not None
        assert t.proposal.rule == "rjob-shed"
        assert t.want == 2

    def test_idle_after_violated_resets_comfort(self, job_cr_spec):
        view = ServiceView("ns", "svc")
        view.commit(3, now=0, cause="boot-seed")
        # Comfortable tick
        _ = self._tick(view, job_cr_spec, {"queue_depth": Reading(0, "ok")},
                       physical=3, now=100)
        assert view.comfort_s == 0
        # Violated tick — comfort resets
        _ = self._tick(view, job_cr_spec, {"queue_depth": Reading(50, "ok")},
                       physical=3, now=200)
        assert view.comfort_s is None

    def test_cr_max_shrink_compresses_immediately(self, job_cr_spec):
        view = ServiceView("ns", "svc")
        view.commit(3, now=0, cause="boot-seed")
        cr = dict(job_cr_spec)
        cr["maximumDeployment"] = {"type": "replica", "value": 2}
        readings = {"queue_depth": Reading(50, "ok")}   # violated, but irrelevant
        t = self._tick(view, cr, readings, physical=3, now=10)
        assert view.committed == 2
        assert t.want == 2

    def test_missing_max_skips_service(self, job_cr_spec):
        cr = dict(job_cr_spec)
        cr.pop("maximumDeployment")
        view = ServiceView("ns", "svc")
        t = self._tick(view, cr, {"queue_depth": Reading(0, "ok")},
                       physical=2, now=100)
        assert t.skip is True
        assert t.hold_reason.startswith("hold-no-max-in-cr")


# ---------- Controller integration ----------

class TestControllerJobIntegration:
    def _setup_k8s(self, fake_k8s, ns, svc, replicas=2, gpr=1):
        pool, cap = "NVIDIA-H100-80GB-HBM3", 8
        fake_k8s.placements[(ns, svc)] = _placement(pool=pool, gpr=gpr,
                                                     spec_replicas=replicas)
        fake_k8s.capacity = {pool: cap}

    def test_job_service_flows_through_tick(
            self, fake_slo, fake_k8s, fake_signals, clock, job_cr_spec):
        """End-to-end: job CR → view created → want computed → snapshot has it."""
        ns, svc = "ns", "svc"
        self._setup_k8s(fake_k8s, ns, svc, replicas=2, gpr=1)
        fake_signals.set_replicas_ready(2)
        fake_signals.set_queue_depth(ns, svc, 0)   # idle → COMFORTABLE
        c = _controller_with_job(fake_slo, fake_k8s, fake_signals, clock, job_cr_spec)
        c.tick()
        snap = c.snapshot()
        rows = {(d["namespace"], d["serviceId"]): d["replicas"]["active"]
                for d in snap["decisions"]}
        assert (ns, svc) in rows
        assert rows[(ns, svc)] == 2              # seeded from spec_replicas

    def test_job_service_upscales_when_violated_and_cooldown_open(
            self, fake_slo, fake_k8s, fake_signals, clock, job_cr_spec):
        ns, svc = "ns", "svc"
        self._setup_k8s(fake_k8s, ns, svc, replicas=2, gpr=1)
        fake_signals.set_replicas_ready(2)
        # per=6, ratio 1.2: violated but under the J1a surge ratio
        fake_signals.set_queue_depth(ns, svc, 12)
        c = _controller_with_job(fake_slo, fake_k8s, fake_signals, clock, job_cr_spec)
        c.tick()                                   # seed tick: commits 2
        clock.advance(UP_COOLDOWN_S + 1)
        c.tick()                                   # gate open now; fires
        snap = c.snapshot()
        rows = {(d["namespace"], d["serviceId"]): d["replicas"]["active"]
                for d in snap["decisions"]}
        assert rows[(ns, svc)] == 3              # 2 + 1

    def test_job_service_surges_without_cooldown(
            self, fake_slo, fake_k8s, fake_signals, clock, job_cr_spec):
        """J1a: a deep backlog moves the served count with the up-cooldown
        still closed."""
        ns, svc = "ns", "svc"
        self._setup_k8s(fake_k8s, ns, svc, replicas=2, gpr=1)
        fake_signals.set_replicas_ready(2)
        fake_signals.set_queue_depth(ns, svc, 50)  # per=25, ratio 5
        c = _controller_with_job(fake_slo, fake_k8s, fake_signals, clock, job_cr_spec)
        c.tick()
        clock.advance(60)                          # well inside the cooldown
        c.tick()
        snap = c.snapshot()
        rows = {(d["namespace"], d["serviceId"]): d["replicas"]["active"]
                for d in snap["decisions"]}
        assert rows[(ns, svc)] == 4              # 2 + 5×1, capped at 2×2

    def test_job_service_does_not_exceed_cr_max(
            self, fake_slo, fake_k8s, fake_signals, clock, job_cr_spec):
        ns, svc = "ns", "svc"
        self._setup_k8s(fake_k8s, ns, svc, replicas=2, gpr=1)
        cr = dict(job_cr_spec)
        cr["maximumDeployment"] = {"type": "replica", "value": 2}
        fake_signals.set_replicas_ready(2)
        fake_signals.set_queue_depth(ns, svc, 50)
        c = _controller_with_job(fake_slo, fake_k8s, fake_signals, clock, cr)
        c.tick()
        clock.advance(UP_COOLDOWN_S + 1)
        c.tick()
        rows = {(d["namespace"], d["serviceId"]): d["replicas"]["active"]
                for d in c.snapshot()["decisions"]}
        assert rows[(ns, svc)] == 2

    def test_job_signal_missing_holds_at_committed(
            self, fake_slo, fake_k8s, fake_signals, clock, job_cr_spec):
        ns, svc = "ns", "svc"
        self._setup_k8s(fake_k8s, ns, svc, replicas=2, gpr=1)
        fake_signals.set_replicas_ready(2)
        fake_signals.set_queue_depth(ns, svc, 0)   # start healthy
        c = _controller_with_job(fake_slo, fake_k8s, fake_signals, clock, job_cr_spec)
        c.tick()
        clock.advance(UP_COOLDOWN_S + 1)
        # Now signal goes missing — must hold, not shed nor fire
        fake_signals.set_queue_depth(ns, svc, None)   # → missing_series
        c.tick()
        rows = {(d["namespace"], d["serviceId"]): d["replicas"]["active"]
                for d in c.snapshot()["decisions"]}
        assert rows[(ns, svc)] == 2

    def test_job_and_llm_coexist_in_same_tick(
            self, fake_slo, fake_k8s, fake_signals, clock,
            cr_spec, job_cr_spec):
        """One llm service + one job service share a tick and planner gap."""
        ns = "ns"
        pool = "NVIDIA-H100-80GB-HBM3"
        # llm service
        fake_slo.set(ns, "llm-svc", cr_spec)
        fake_k8s.placements[(ns, "llm-svc")] = _placement(pool=pool, gpr=1,
                                                           spec_replicas=2)
        # job service
        from conftest import FakeSLOStore
        fake_slo_job = FakeSLOStore(specs={(ns, "svc"): job_cr_spec},
                                    plural="jobslorequirements")
        fake_k8s.placements[(ns, "svc")] = _placement(pool=pool, gpr=1,
                                                       spec_replicas=2)
        fake_k8s.capacity = {pool: 8}
        fake_signals.set_replicas_ready(2)
        fake_signals.set_queue_depth(ns, "svc", 0)      # job: idle
        # llm signals default to missing_series → hold
        c = Controller(slo=fake_slo, k8s=fake_k8s, signals=fake_signals,
                       clock=clock, slo_job=fake_slo_job, tick_seconds=60)
        c.tick()
        rows = {(d["namespace"], d["serviceId"]): d["replicas"]["active"]
                for d in c.snapshot()["decisions"]}
        assert rows[(ns, "llm-svc")] == 2
        assert rows[(ns, "svc")] == 2

    def test_job_uses_job_replicas_ready_not_llm_signal(
            self, fake_slo, fake_k8s, fake_signals, clock, job_cr_spec):
        """Jobs read physical via kube-state-metrics (job_replicas_ready),
        not the LLM bodylog replicas_ready. Pin the regression: if the
        controller ever re-checks which signal to call based on spec
        shape or reversed the branch, this test fails."""
        ns, svc = "ns", "svc"
        self._setup_k8s(fake_k8s, ns, svc, replicas=2, gpr=1)
        fake_signals.set_replicas_ready(2)        # shared setter; both fakes read it
        fake_signals.set_queue_depth(ns, svc, 0)
        c = _controller_with_job(fake_slo, fake_k8s, fake_signals, clock, job_cr_spec)
        c.tick()
        # Filter calls to the job service only (llm services would
        # legitimately call replicas_ready; we only care about svc here).
        job_calls = [c_ for c_ in fake_signals.calls
                     if c_[0] == "job_replicas_ready" and c_[1] == ns and c_[2] == svc]
        llm_calls = [c_ for c_ in fake_signals.calls
                     if c_[0] == "replicas_ready" and c_[1] == ns and c_[2] == svc]
        assert job_calls, "expected job_replicas_ready to be called for the job service"
        assert not llm_calls, "job service must NOT call LLM replicas_ready"

    def test_job_cr_deleted_frees_ledger_entry(
            self, fake_slo, fake_k8s, fake_signals, clock, job_cr_spec):
        ns, svc = "ns", "svc"
        self._setup_k8s(fake_k8s, ns, svc, replicas=2, gpr=1)
        fake_signals.set_replicas_ready(2)
        fake_signals.set_queue_depth(ns, svc, 0)
        from conftest import FakeSLOStore
        fake_slo_job = FakeSLOStore(specs={(ns, svc): job_cr_spec},
                                    plural="jobslorequirements")
        c = Controller(slo=fake_slo, k8s=fake_k8s, signals=fake_signals,
                       clock=clock, slo_job=fake_slo_job, tick_seconds=60)
        c.tick()
        assert (ns, svc) in c._views
        fake_slo_job.delete(ns, svc)
        clock.advance(1)
        c.tick()
        assert (ns, svc) not in c._views


class TestJobStuckRamp:
    """#20 on the job path: same direction rule as LLM."""

    def test_stuck_ramp_sheds_one_step_off_committed(self, job_cr_spec):
        view = ServiceView("ns", "svc")
        view.commit(6, now=0, cause="boot-seed")
        readings = {"queue_depth": Reading(0, "ok")}
        view.step(readings, _placement(spec_replicas=6), job_cr_spec, 2,
                  DOWN_COOLDOWN_S, kind="job")
        t = view.step(readings, _placement(spec_replicas=6), job_cr_spec, 2,
                      DOWN_COOLDOWN_S + COMFORT_SUSTAIN_S, kind="job")
        assert t.proposal.rule == "rjob-shed" and t.proposal.replicas == 1
        assert t.want == 5                       # 6 - 1, not ready=2
        assert t.hold_reason.startswith("shed-in-ramp")


class TestJobSurgeRamp:
    """J1a over a ramp: a fixed backlog of 500, maxDepth 10, 10 ready.

    The surge is sized off ready, so it re-fires as pods land, but it is
    bounded: committed never runs past 2× ready or past backlog/maxDepth
    (= 50, depth/replica exactly at maxDepth), and it stops once
    ready > backlog / (2 × maxDepth) = 25.
    """

    def test_replay(self, job_cr_spec):
        backlog, max_depth = 500, 10
        cr = dict(job_cr_spec,
                  queue={"maxDepth": max_depth, "promql": "q"},
                  maximumDeployment={"type": "replica", "value": 100})
        view = ServiceView("ns", "svc")
        view.commit(10, now=0, cause="boot-seed")
        readings = {"queue_depth": Reading(backlog, "ok")}
        ready, now, rules = 10, 60, []
        while True:
            t = view.step(readings, _placement(spec_replicas=view.committed),
                          cr, ready, now, kind="job")
            if t.want != view.committed:
                # Every move is J1a — the up-cooldown never opens here —
                # and lands within 2× what is up right now.
                assert t.proposal.rule == "rjob-surge"
                assert t.want <= 2 * ready
                view.commit(t.want, now=now, cause="test")
            assert view.committed <= backlog / max_depth
            rules.append((ready, t.proposal and t.proposal.rule, view.committed))
            if ready == view.committed:
                break
            ready += 1                           # one pod lands per tick
            now += 60

        surged = [r for r, rule, _ in rules if rule == "rjob-surge"]
        assert surged[0] == 10
        assert max(surged) <= backlog // (2 * max_depth)    # ≤ 25
        assert all(rule != "rjob-surge" for r, rule, _ in rules if r > 25)
        # Lands at 1.5–2× maxDepth per replica, then J1b's gated step owns it.
        final = view.committed
        assert 2 * max_depth > backlog / final > max_depth
