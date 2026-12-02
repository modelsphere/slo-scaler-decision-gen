"""ModelFleet trafficPolicy, v0 (fleet.py).

Pure parts (policy, diff, hold rules, decide) are tested directly; the
FleetManager runs against a fake CustomObjectsApi that records every apply
body, so "we only ever send spec.trafficPolicy" is checked on the exact dict
that would reach the API server.
"""

import json

import pytest
from kubernetes.client.rest import ApiException

from decision_gen import fleet
from decision_gen.controller import Controller
from decision_gen.fleet import (
    FIELD_MANAGER, MANAGED_ANNOTATION, FleetManager, decide, parse_service_ref,
    policy_v0, same_policy,
)
from decision_gen.k8s_state import Placement


# ---------- fixtures ----------

def _placement(ns, svc, replicas, pool="H100", kind="deployment"):
    return Placement(namespace=ns, name=svc, kind=kind, pool=pool,
                     gpus_per_replica=1, workload_name=svc,
                     spec_replicas=replicas)


def _member(name, ref, disabled=None, **backend):
    m = {"name": name,
         "backend": {"modelRouteRef": name, **({"serviceRef": ref} if ref else {}), **backend},
         "hardware": {"vendor": "nvidia", "model": "X"}}
    if disabled is not None:
        m["disabled"] = disabled
    return m


def _fleet(members, managed=True, policy=None, generation=3, observed=3,
           owned=False, name="f", ns="llm-route"):
    meta = {"name": name, "namespace": ns, "generation": generation,
            "annotations": {MANAGED_ANNOTATION: "managed"} if managed else {}}
    if owned:
        meta["managedFields"] = [{
            "manager": FIELD_MANAGER, "operation": "Apply",
            "fieldsV1": {"f:spec": {"f:trafficPolicy": {"f:members": {}}}},
        }]
    spec = {"modelName": "m", "members": members}
    if policy is not None:
        spec["trafficPolicy"] = policy
    return {"metadata": meta, "spec": spec,
            "status": {"observedGeneration": observed}}


class FakeCustom:
    def __init__(self, items=(), apply_error=None, list_error=None):
        self.items = list(items)
        self.applied = []          # (ns, name, body dict, kwargs)
        self.apply_error = apply_error
        self.list_error = list_error

    def list_cluster_custom_object(self, group, version, plural):
        assert (group, version, plural) == (fleet.GROUP, fleet.VERSION, fleet.PLURAL)
        if self.list_error:
            raise self.list_error
        return {"items": self.items}

    def patch_namespaced_custom_object(self, group, version, ns, plural, name,
                                       body, **kw):
        if self.apply_error:
            raise self.apply_error
        # The real client (>=35) refuses a str body; so does this fake.
        assert isinstance(body, dict), type(body)
        self.applied.append((ns, name, body, kw))


def _mgr(mode, items, placements, **custom_kw):
    api = FakeCustom(items, **custom_kw)
    m = FleetManager(mode, lambda: api,
                     lambda ns, svc: placements.get((ns, svc)))
    return m, api


TWO = [_member("a100", "llm-route/svc-a"), _member("h100", "llm-route/svc-h")]
PL = {("llm-route", "svc-a"): _placement("llm-route", "svc-a", 2, "A100"),
      ("llm-route", "svc-h"): _placement("llm-route", "svc-h", 1, "H100")}


# ---------- pure ----------

def test_parse_service_ref():
    assert parse_service_ref("ns/svc") == ("ns", "svc")
    assert parse_service_ref("ns/svc.v2-1") == ("ns", "svc.v2-1")
    for bad in ("svc", "/svc", "ns/", "ns/svc/x", "NS/svc", "ns/-svc", None, 3,
                "ns/" + "a" * 260):
        assert parse_service_ref(bad) is None, bad


def test_policy_v0_sums_and_rounds_stably():
    p = policy_v0({"b": 1, "a": 2})
    assert p == [{"name": "a", "tier": 0, "weight": 67},
                 {"name": "b", "tier": 0, "weight": 33}]
    three = policy_v0({"x": 1, "y": 1, "z": 1})
    assert [m["weight"] for m in three] == [34, 33, 33]  # tie → by name
    for reps in ({"a": 1}, {"a": 3, "b": 7, "c": 0}, {"a": 1, "b": 1, "c": 1, "d": 4}):
        assert sum(m["weight"] for m in policy_v0(reps)) == 100
    assert policy_v0({"only": 5}) == [{"name": "only", "tier": 0, "weight": 100}]


def test_policy_v0_small_share_never_rounds_out_of_rotation():
    # 1 of 300 replicas is 0.33%, which rounds to 0 at whole percent.
    p = {m["name"]: m["weight"] for m in policy_v0({"big": 299, "small": 1})}
    assert p == {"big": 99, "small": 1}
    many = {f"m{i:02d}": 1 for i in range(31)}
    many["huge"] = 10000
    w = {m["name"]: m["weight"] for m in policy_v0(many)}
    assert sum(w.values()) == 100 and min(w.values()) == 1 and w["huge"] == 69


def test_policy_v0_zero_member_listed_and_all_zero_is_none():
    p = policy_v0({"a": 0, "b": 2})
    assert {m["name"]: m["weight"] for m in p} == {"a": 0, "b": 100}
    assert policy_v0({"a": 0, "b": 0}) is None


def test_policy_v0_independent_of_input_order():
    assert policy_v0(dict([("b", 1), ("a", 1), ("c", 1)])) == \
        policy_v0(dict([("c", 1), ("a", 1), ("b", 1)]))


def test_same_policy_ignores_reason_revision_and_order():
    computed = policy_v0({"a": 1, "b": 1})
    live = {"members": list(reversed(computed)), "reason": "old", "revision": 9}
    assert same_policy(live, computed)
    # Tier omitted on the live object means 0, as autoconfig reads it.
    live2 = {"members": [{"name": "a", "weight": 50}, {"name": "b", "weight": 50}]}
    assert same_policy(live2, computed)
    assert not same_policy(None, computed)
    assert not same_policy({"members": computed[:1]}, computed)
    assert not same_policy({"members": [{**computed[0], "tier": 1}, computed[1]]}, computed)


# ---------- resolve + decide ----------

def _view(obj, placements=PL):
    m, _ = _mgr("apply", [], placements)
    return m.resolve(obj)


def test_resolve_two_cards():
    v = _view(_fleet(TWO))
    assert [(m.name, m.pool, m.committed, m.problem) for m in v.members] == [
        ("a100", "A100", 2, None), ("h100", "H100", 1, None)]
    assert v.computed == policy_v0({"a100": 2, "h100": 1})


def test_member_service_in_another_namespace():
    obj = _fleet([_member("x", "other-ns/svc")])
    v = _view(obj, {("other-ns", "svc"): _placement("other-ns", "svc", 1)})
    assert v.members[0].problem is None and v.computed[0]["weight"] == 100


@pytest.mark.parametrize("members, placements, why", [
    ([_member("a100", None), TWO[1]], PL, "no backend.serviceRef"),
    ([_member("a100", "svc-a"), TWO[1]], PL, "malformed"),
    ([_member("a100", "llm-route/gone"), TWO[1]], PL, "no workload"),
    (TWO, {**PL, ("llm-route", "svc-a"): _placement(
        "llm-route", "svc-a", 1, kind="disaggregatedset")}, "disaggregatedset"),
    (TWO, {("llm-route", "svc-a"): _placement("llm-route", "svc-a", 0),
           ("llm-route", "svc-h"): _placement("llm-route", "svc-h", 0)},
     "sum to 0"),
    ([], PL, "no members"),
])
def test_holds(members, placements, why):
    a = decide(_view(_fleet(members), placements), "apply")
    assert a.kind == "none" and a.result.startswith("held:") and why in a.result


def test_hold_while_autoconfig_is_behind():
    a = decide(_view(_fleet(TWO, generation=4, observed=3)), "apply")
    assert a.kind == "none" and "autoconfig behind" in a.result


def test_no_fallback_to_model_route_name():
    """A member without serviceRef is not resolved from modelRouteRef, even
    when a workload with that name exists."""
    obj = _fleet([_member("svc-a", None)])
    v = _view(obj, {("llm-route", "svc-a"): _placement("llm-route", "svc-a", 1)})
    assert v.members[0].problem and v.computed is None


def test_unchanged_policy_is_not_written():
    live = {"members": policy_v0({"a100": 2, "h100": 1}), "revision": 4, "reason": "x"}
    assert decide(_view(_fleet(TWO, policy=live)), "apply").result == "unchanged"


def test_write_body_is_only_traffic_policy():
    obj = _fleet([_member("a100", "llm-route/svc-a", disabled=True), TWO[1]],
                 policy={"members": [], "revision": 4})
    obj["spec"]["defaultMember"] = "h100"
    a = decide(_view(obj), "apply")
    assert a.kind == "write"
    assert a.body == {
        "apiVersion": "routing.modelsphere.dev/v1alpha1",
        "kind": "ModelFleet",
        "metadata": {"name": "f", "namespace": "llm-route"},
        "spec": {"trafficPolicy": {
            # disabled member keeps its computed weight; autoconfig keeps it
            # out of rotation, and we never touch the flag.
            "members": [{"name": "a100", "tier": 0, "weight": 67},
                        {"name": "h100", "tier": 0, "weight": 33}],
            "reason": "v0: tier 0, weight by committed replicas (a100=2, h100=1)",
            "revision": 5,
        }},
    }


def test_reason_fits_crd_limit():
    reps = {f"member-{i:02d}-" + "x" * 40: 1 for i in range(10)}
    assert len(fleet.reason_v0(reps)) <= 256


@pytest.mark.parametrize("mode, managed, owned, kind, result", [
    ("dry-run", True, False, "none", "dry-run: would write"),
    ("apply", True, False, "write", "written"),
    ("dry-run", False, False, "none", "not-managed"),
    ("apply", False, False, "none", "not-managed"),
    ("apply", False, True, "release", "released"),
    ("dry-run", False, True, "none", "dry-run: would release"),
])
def test_mode_and_opt_in(mode, managed, owned, kind, result):
    a = decide(_view(_fleet(TWO, managed=managed, owned=owned)), mode)
    assert (a.kind, a.result) == (kind, result)


def test_release_body_has_no_fields():
    a = decide(_view(_fleet(TWO, managed=False, owned=True)), "apply")
    assert a.body == {"apiVersion": "routing.modelsphere.dev/v1alpha1",
                      "kind": "ModelFleet",
                      "metadata": {"name": "f", "namespace": "llm-route"}}


def test_owned_needs_our_manager_and_apply():
    other = {"managedFields": [{"manager": "kubectl", "operation": "Apply",
                                "fieldsV1": {"f:spec": {"f:trafficPolicy": {}}}}]}
    update = {"managedFields": [{"manager": FIELD_MANAGER, "operation": "Update",
                                 "fieldsV1": {"f:spec": {"f:trafficPolicy": {}}}}]}
    assert not fleet.owns_traffic_policy(other)
    assert not fleet.owns_traffic_policy(update)
    assert not fleet.owns_traffic_policy({})


# ---------- FleetManager I/O ----------

def test_apply_sends_ssa_with_our_manager_no_force():
    m, api = _mgr("apply", [_fleet(TWO)], PL)
    m.tick()
    [(ns, name, body, kw)] = api.applied
    assert (ns, name) == ("llm-route", "f")
    assert kw == {"field_manager": "decision-gen", "force": False,
                  "_content_type": "application/apply-patch+yaml"}
    assert set(body["spec"]) == {"trafficPolicy"}
    [row] = m.snapshot()["fleets"]
    assert row["result"] == "written" and row["members"][0]["pool"] == "A100"


def test_dry_run_and_off_never_write():
    for mode in ("dry-run", "off"):
        m, api = _mgr(mode, [_fleet(TWO), _fleet(TWO, managed=False, owned=True)], PL)
        m.tick()
        assert api.applied == []
    m, _ = _mgr("off", [_fleet(TWO)], PL)
    m.tick()
    assert m.snapshot() == {"mode": "off", "fleets": []}


def test_bad_mode_refused():
    with pytest.raises(ValueError):
        FleetManager("Apply", lambda: None, lambda ns, svc: None)


def test_conflict_reported_not_forced():
    err = ApiException(status=409, reason="Conflict")
    err.body = json.dumps({"message": 'Apply failed with 1 conflict: conflict with "kubectl-edit"'})
    m, api = _mgr("apply", [_fleet(TWO)], PL, apply_error=err)
    m.tick()
    [row] = m.snapshot()["fleets"]
    assert row["result"].startswith("conflict:") and "kubectl-edit" in row["result"]


def test_one_bad_fleet_does_not_stop_the_others():
    def resolve(ns, svc):
        if svc == "boom":
            raise RuntimeError("api down")
        return PL.get((ns, svc))
    api = FakeCustom([_fleet([_member("x", "llm-route/boom")], name="bad"),
                      _fleet(TWO, name="good")])
    m = FleetManager("apply", lambda: api, resolve)
    m.tick()
    rows = {r["name"]: r["result"] for r in m.snapshot()["fleets"]}
    assert rows["bad"].startswith("error:") and rows["good"] == "written"
    assert [a[1] for a in api.applied] == ["good"]


def test_list_failure_is_reported_and_crd_absent_is_empty():
    m, _ = _mgr("dry-run", [], PL, list_error=ApiException(status=404))
    m.tick()
    assert m.snapshot() == {"mode": "dry-run", "fleets": []}
    m, _ = _mgr("dry-run", [], PL, list_error=ApiException(status=500))
    m.tick()
    assert "list failed" in m.snapshot()["error"]


# ---------- controller wiring ----------

class _CountingFleets:
    def __init__(self):
        self.calls = 0
        self.ctl = None
        self.seen = None

    def tick(self):
        self.calls += 1
        if self.ctl is not None:
            self.seen = self.ctl.snapshot()


def test_controller_runs_fleet_step_after_publish(
        fake_slo, fake_k8s, fake_signals, clock, cr_spec):
    fake_slo.set("ns", "svc", cr_spec)
    fake_k8s.placements[("ns", "svc")] = _placement("ns", "svc", 2)
    fake_k8s.capacity = {"H100": 64}
    fake_signals.set_replicas_ready(2)
    fl = _CountingFleets()
    ctl = Controller(slo=fake_slo, k8s=fake_k8s, signals=fake_signals,
                     clock=clock, fleets=fl)
    fl.ctl = ctl
    ctl.tick()
    assert fl.calls == 1
    # The fleet step saw this tick's published snapshot, not the boot one.
    assert [d["serviceId"] for d in fl.seen["decisions"]] == ["svc"]


def test_controller_runs_fleet_step_even_when_decide_raises(
        fake_slo, fake_k8s, fake_signals, clock, cr_spec):
    fake_slo.set("ns", "svc", cr_spec)

    def broken():
        raise RuntimeError("pool read failed")
    fake_k8s.pool_capacity = broken
    fl = _CountingFleets()
    ctl = Controller(slo=fake_slo, k8s=fake_k8s, signals=fake_signals,
                     clock=clock, fleets=fl)
    with pytest.raises(RuntimeError):
        ctl.tick()
    assert fl.calls == 1


def test_fleets_not_ready_until_first_pass():
    m, _ = _mgr("dry-run", [_fleet(TWO)], PL)
    assert not m.ready()
    m.tick()
    assert m.ready()
    assert FleetManager("off", lambda: None, lambda ns, svc: None).ready()


def test_deleting_fleet_is_skipped():
    obj = _fleet(TWO)
    obj["metadata"]["deletionTimestamp"] = "2026-12-01T00:00:00Z"
    m, api = _mgr("apply", [obj], PL)
    m.tick()
    assert api.applied == [] and m.snapshot()["fleets"][0]["result"] == "deleting"


def test_apply_on_the_wire():
    """The real client, against a local HTTP server: what the API server
    would receive. The fake above cannot catch a client-side refusal."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from kubernetes import client

    seen = {}

    class H(BaseHTTPRequestHandler):
        def do_PATCH(self):
            n = int(self.headers["Content-Length"])
            seen.update(path=self.path, ct=self.headers["Content-Type"],
                        body=json.loads(self.rfile.read(n)))
            out = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        cfg = client.Configuration()
        cfg.host = f"http://127.0.0.1:{httpd.server_port}"
        api = client.CustomObjectsApi(client.ApiClient(cfg))

        class Lister:
            def list_cluster_custom_object(self, *a):
                return {"items": [_fleet(TWO)]}

            def patch_namespaced_custom_object(self, *a, **kw):
                return api.patch_namespaced_custom_object(*a, **kw)

        m = FleetManager("apply", lambda: Lister(),
                         lambda ns, svc: PL.get((ns, svc)))
        m.tick()
        assert m.snapshot()["fleets"][0]["result"] == "written"
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert seen["ct"] == "application/apply-patch+yaml"
    assert seen["path"] == ("/apis/routing.modelsphere.dev/v1alpha1/namespaces/"
                            "llm-route/modelfleets/f?fieldManager=decision-gen&force=false")
    assert set(seen["body"]["spec"]) == {"trafficPolicy"}
