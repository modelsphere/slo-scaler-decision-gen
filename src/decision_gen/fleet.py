"""ModelFleet traffic policy, v0.

A ModelFleet (routing.modelsphere.dev/v1alpha1, owned by autoconfig) puts
several single-hardware services behind one model name; the gateway's
ai-backend-router plugin splits requests across them by tier and weight.
Three writers share the object, each owning one subtree under Server-Side
Apply: the console (spec except trafficPolicy), autoconfig (status), and
this process — `spec.trafficPolicy`, nothing else.

v0 reads every fleet, resolves each member to its service, and writes a
deliberately simple policy: every member in tier 0, weight proportional to
the member's committed replicas (its workload's spec.replicas). It changes
no scaling decision.

Layout:
  - pure:  parse_service_ref, policy_v0, same_policy, decide
  - I/O:   FleetManager — lists fleets, resolves placements, applies

`decide` is the only place a write is chosen. It is a pure function of the
resolved fleet and the mode, so every hold rule is testable without a
cluster.

This is the only module in decision-gen that writes to the cluster.
"""

import json
import logging
import re
import threading
from dataclasses import dataclass, field

from kubernetes.client.rest import ApiException

log = logging.getLogger(__name__)

GROUP = "routing.modelsphere.dev"
VERSION = "v1alpha1"
PLURAL = "modelfleets"
KIND = "ModelFleet"

# Our Server-Side Apply identity. Every write goes out under this name, and
# "do we own trafficPolicy" is read back from managedFields under it — which
# is what keeps this process stateless across restarts.
FIELD_MANAGER = "decision-gen"

# Per-fleet opt-in. Absent (or any other value) = we never write to it.
MANAGED_ANNOTATION = "decision-gen.modelsphere.dev/traffic-policy"
MANAGED_VALUE = "managed"

# Where a member names its service: "<namespace>/<serviceId>". Requested
# from the CRD owner (modelsphere/autoconfig#25); the name is not final, so
# it lives in exactly one place.
SERVICE_REF_PATH = ("backend", "serviceRef")

# The total decision-gen's weights sum to: whole percent. The plugin treats
# weights as relative (0..10000 allowed), so any total routes the same;
# percent is what people read and write. autoconfig still renormalises each
# tier to 10000 in status.effectiveWeight.
WEIGHT_TOTAL = 100
REASON_MAX = 256  # CRD maxLength on trafficPolicy.reason

MODES = ("off", "dry-run", "apply")

_DNS_LABEL = r"[a-z0-9]([-a-z0-9]*[a-z0-9])?"
_SERVICE_REF = re.compile(rf"^({_DNS_LABEL})/([a-z0-9]([-a-z0-9.]*[a-z0-9])?)$")


# ---------- pure ----------

def parse_service_ref(ref):
    """'<namespace>/<serviceId>' → (namespace, serviceId), else None.

    Both parts are required. A bare name is refused rather than defaulted
    to the fleet's namespace: a member's service may live elsewhere, and a
    wrong default resolves silently to the wrong workload."""
    if not isinstance(ref, str) or len(ref) > 253:
        return None
    m = _SERVICE_REF.match(ref)
    if m is None:
        return None
    return m.group(1), m.group(3)


def policy_v0(replicas):
    """{member: committed replicas} → [{name, tier, weight}] sorted by name,
    or None when the replicas sum to 0.

    Every member is in tier 0. Weights sum to exactly WEIGHT_TOTAL by
    largest-remainder rounding, ties broken by name, so the same input
    always gives the same output — an unstable split would be a write, and
    a gateway config push, on every tick.

    A member with replicas never gets 0: at whole-percent steps a share
    under 0.5% would round to 0, and weight 0 takes a member out of
    rotation. It gets 1, taken from the largest weight (ties by name). The
    CRD allows at most 32 members, so the total always fits."""
    total = sum(replicas.values())
    if total <= 0:
        return None
    names = sorted(replicas)
    weights = {}
    rems = []
    left = WEIGHT_TOTAL
    for name in names:
        q, r = divmod(replicas[name] * WEIGHT_TOTAL, total)
        weights[name] = q
        left -= q
        rems.append((-r, name))
    for _, name in sorted(rems)[:left]:
        weights[name] += 1
    for name in names:
        if replicas[name] > 0 and weights[name] == 0:
            donor = min(names, key=lambda n: (-weights[n], n))
            weights[donor] -= 1
            weights[name] = 1
    return [{"name": n, "tier": 0, "weight": weights[n]} for n in names]


def _policy_key(members):
    return sorted((m["name"], int(m.get("tier") or 0), int(m["weight"]))
                  for m in members)


def same_policy(live, computed):
    """True when the live policy routes exactly like `computed`.

    Only name, tier and weight count. A reason or revision difference never
    causes a write: each write bumps the fleet's generation and pushes the
    gateway's config."""
    if live is None:
        return False
    return _policy_key(live.get("members") or []) == _policy_key(computed)


def reason_v0(replicas):
    parts = ", ".join(f"{n}={replicas[n]}" for n in sorted(replicas))
    reason = f"v0: tier 0, weight by committed replicas ({parts})"
    if len(reason) > REASON_MAX:
        reason = reason[:REASON_MAX - 1] + "…"
    return reason


def owns_traffic_policy(metadata):
    """True when our field manager currently owns spec.trafficPolicy."""
    for entry in metadata.get("managedFields") or []:
        if entry.get("manager") != FIELD_MANAGER:
            continue
        if entry.get("operation") != "Apply":
            continue
        spec = (entry.get("fieldsV1") or {}).get("f:spec") or {}
        if "f:trafficPolicy" in spec:
            return True
    return False


@dataclass
class MemberView:
    name: str
    service_ref: str = None
    namespace: str = None
    service_id: str = None
    hardware: dict = None
    disabled: bool = False
    # From the workload, through K8sState.resolve_placement.
    pool: str = None
    workload_kind: str = None
    committed: int = None
    # From fleet status, written by autoconfig.
    phase: str = None
    ready_replicas: int = None
    tier: int = None
    effective_weight: int = None
    # Why the member did not resolve; None when it did.
    problem: str = None


@dataclass
class FleetView:
    namespace: str
    name: str
    model_name: str = None
    managed: bool = False
    owned: bool = False          # we own spec.trafficPolicy right now
    generation: int = None
    observed_generation: int = None
    members: list = field(default_factory=list)
    live: dict = None            # spec.trafficPolicy as it is
    computed: list = None        # policy_v0 output, None when it can't be built
    result: str = None
    error: str = None            # resolution failure for the whole fleet


@dataclass(frozen=True)
class Action:
    """What `decide` chose. kind: 'write' | 'release' | 'none'."""
    kind: str
    result: str
    body: dict = None


def _apply_body(view, trafficPolicy=None):
    body = {
        "apiVersion": f"{GROUP}/{VERSION}",
        "kind": KIND,
        "metadata": {"name": view.name, "namespace": view.namespace},
    }
    if trafficPolicy is not None:
        body["spec"] = {"trafficPolicy": trafficPolicy}
    return body


def _hold_reason(view):
    """Why a managed fleet must not be written this tick, or None."""
    if view.error:
        return view.error
    bad = [m for m in view.members if m.problem]
    if bad:
        return "; ".join(f"{m.name}: {m.problem}" for m in bad)
    if view.computed is None:
        return "committed replicas sum to 0"
    if (view.generation is not None
            and (view.observed_generation or 0) < view.generation):
        return (f"autoconfig behind (observedGeneration="
                f"{view.observed_generation} < generation={view.generation})")
    return None


def decide(view, mode):
    """The one place a write is chosen. Pure: view + mode → Action."""
    if not view.managed:
        if not view.owned:
            return Action("none", "not-managed")
        # Opt-in withdrawn while we still own the field: a written policy is
        # obeyed as written, so leaving ours behind would freeze the split.
        # An apply with no fields releases everything this manager owns.
        if mode == "apply":
            return Action("release", "released", _apply_body(view))
        return Action("none", "dry-run: would release")

    hold = _hold_reason(view)
    if hold:
        return Action("none", f"held: {hold}")
    if same_policy(view.live, view.computed):
        return Action("none", "unchanged")
    if mode != "apply":
        return Action("none", "dry-run: would write")

    replicas = {m.name: m.committed for m in view.members}
    live_rev = (view.live or {}).get("revision") or 0
    policy = {
        "members": view.computed,
        "reason": reason_v0(replicas),
        "revision": int(live_rev) + 1,
    }
    return Action("write", "written", _apply_body(view, policy))


# ---------- I/O ----------

def _status_members(obj):
    return {m.get("name"): m
            for m in ((obj.get("status") or {}).get("members") or [])}


def _get_path(d, path):
    for k in path:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


class FleetManager:
    """Reads every ModelFleet each tick and, in apply mode, writes the
    trafficPolicy of the ones that opted in.

    Collaborators are injected: `custom_api`, a zero-argument callable
    returning a CustomObjectsApi (K8sState._custom_api, built lazily), and
    `resolve_placement(namespace, service_id)` — the same lookup scaling
    uses, so a fleet member and a scaled service can never disagree about
    which workload, pool or replica count they mean."""

    def __init__(self, mode, custom_api, resolve_placement):
        if mode not in MODES:
            raise ValueError(
                f"TRAFFIC_POLICY_MODE={mode!r}: must be one of {', '.join(MODES)}")
        self.mode = mode
        self._custom = custom_api
        self._resolve = resolve_placement
        self._lock = threading.Lock()
        self._last = {"mode": mode, "fleets": []}
        # Set once a full pass has finished. Until then the empty list above
        # is a placeholder, not "there are no fleets". Mode off has nothing
        # to wait for.
        self._ticked = threading.Event()
        if mode == "off":
            self._ticked.set()

    def snapshot(self):
        with self._lock:
            return self._last

    def ready(self):
        return self._ticked.is_set()

    def tick(self):
        """One pass over every fleet. Never raises: a failure here must not
        reach the scaling decision, and one fleet must not stop the rest."""
        if self.mode == "off":
            return
        out = {"mode": self.mode, "fleets": []}
        try:
            fleets = self._list()
        except Exception as e:      # noqa: BLE001 — reported, never raised
            log.exception("fleet: listing ModelFleets failed")
            out["error"] = f"list failed: {e}"
            fleets = None
        for obj in fleets or []:
            out["fleets"].append(self._one(obj))
        with self._lock:
            self._last = out
        self._ticked.set()

    def _list(self):
        api = self._custom()
        try:
            resp = api.list_cluster_custom_object(GROUP, VERSION, PLURAL)
        except ApiException as e:
            if e.status == 404:
                log.info("fleet: %s.%s not served; no fleets", PLURAL, GROUP)
                return []
            if e.status == 403:
                log.warning("fleet: forbidden listing %s.%s; grant get/list/watch/"
                            "patch on it to the decision-gen ClusterRole",
                            PLURAL, GROUP)
            raise
        return resp.get("items") or []

    def _one(self, obj):
        meta = obj.get("metadata") or {}
        ns, name = meta.get("namespace"), meta.get("name")
        if meta.get("deletionTimestamp"):
            # Finalizer still running; a write would only be a gateway push
            # for a route that is being torn down.
            log.info("fleet %s/%s: deleting; skipped", ns, name)
            return {"namespace": ns, "name": name, "result": "deleting"}
        try:
            view = self.resolve(obj)
            action = decide(view, self.mode)
            view.result = self._act(view, action)
        except Exception as e:      # noqa: BLE001 — per-fleet isolation
            log.exception("fleet %s/%s: failed", ns, name)
            return {"namespace": ns, "name": name, "result": f"error: {e}"}
        level = (logging.WARNING
                 if view.result.startswith(("error", "conflict")) else logging.INFO)
        log.log(level, "fleet %s/%s: %s computed=%s", ns, name, view.result,
                _fmt_policy(view.computed))
        return to_wire(view)

    def resolve(self, obj):
        meta = obj.get("metadata") or {}
        spec = obj.get("spec") or {}
        status = obj.get("status") or {}
        annotations = meta.get("annotations") or {}
        view = FleetView(
            namespace=meta.get("namespace"),
            name=meta.get("name"),
            model_name=spec.get("modelName") or meta.get("name"),
            managed=annotations.get(MANAGED_ANNOTATION) == MANAGED_VALUE,
            owned=owns_traffic_policy(meta),
            generation=meta.get("generation"),
            observed_generation=status.get("observedGeneration"),
            live=spec.get("trafficPolicy"),
        )
        observed = _status_members(obj)
        for m in spec.get("members") or []:
            view.members.append(self._member(m, observed.get(m.get("name")) or {}))
        if not view.members:
            view.error = "no members"
            return view
        if all(mv.problem is None for mv in view.members):
            replicas = {mv.name: mv.committed for mv in view.members}
            view.computed = policy_v0(replicas)
        return view

    def _member(self, m, st):
        mv = MemberView(
            name=m.get("name"),
            hardware=m.get("hardware"),
            disabled=bool(m.get("disabled")),
            phase=st.get("phase"),
            ready_replicas=st.get("readyReplicas"),
            tier=st.get("tier"),
            effective_weight=st.get("effectiveWeight"),
        )
        ref = _get_path(m, SERVICE_REF_PATH)
        mv.service_ref = ref
        if ref is None:
            mv.problem = f"no {'.'.join(SERVICE_REF_PATH)}"
            return mv
        parsed = parse_service_ref(ref)
        if parsed is None:
            mv.problem = f"malformed {'.'.join(SERVICE_REF_PATH)} {ref!r} (want <namespace>/<serviceId>)"
            return mv
        mv.namespace, mv.service_id = parsed
        placement = self._resolve(mv.namespace, mv.service_id)
        if placement is None:
            mv.problem = f"no workload for {ref}"
            return mv
        mv.pool = placement.pool
        mv.workload_kind = placement.kind
        if placement.kind == "disaggregatedset":
            # A DS's spec_replicas is not a replica count of one engine, so
            # it cannot be weighed against a plain replica service.
            mv.problem = "disaggregatedset members are not supported in v0"
            return mv
        mv.committed = int(placement.spec_replicas)
        return mv

    def _act(self, view, action):
        if action.kind == "none":
            return action.result
        try:
            self._apply(view.namespace, view.name, action.body)
        except ApiException as e:
            if e.status == 409:
                # Someone else owns part of trafficPolicy. Never force: a
                # hand-written policy is a human decision to undo.
                return f"conflict: {_api_message(e)}"
            return f"error: {e.status} {_api_message(e)}"
        return action.result

    def _apply(self, namespace, name, body):
        api = self._custom()
        # A dict, not a pre-serialised string: kubernetes>=35 validates the
        # body's type and refuses a str, and both the old client (which
        # special-cases this content type) and the new one (which serialises
        # any structured body for a +yaml type) send a dict as JSON, which
        # is valid YAML for apply. Pinned by test_apply_on_the_wire.
        api.patch_namespaced_custom_object(
            GROUP, VERSION, namespace, PLURAL, name, body,
            field_manager=FIELD_MANAGER, force=False,
            _content_type="application/apply-patch+yaml",
        )


def _api_message(e):
    try:
        return json.loads(e.body).get("message") or e.reason
    except (TypeError, ValueError, AttributeError):
        return e.reason


def _fmt_policy(policy):
    if policy is None:
        return "-"
    return ",".join(f"{m['name']}={m['tier']}/{m['weight']}" for m in policy)


def to_wire(view):
    """/fleets row for one fleet."""
    return {
        "namespace": view.namespace,
        "name": view.name,
        "modelName": view.model_name,
        "managed": view.managed,
        "ownsTrafficPolicy": view.owned,
        "generation": view.generation,
        "observedGeneration": view.observed_generation,
        "members": [
            {
                "name": m.name,
                "serviceRef": m.service_ref,
                "hardware": m.hardware,
                "disabled": m.disabled,
                "pool": m.pool,
                "workloadKind": m.workload_kind,
                "committedReplicas": m.committed,
                "phase": m.phase,
                "readyReplicas": m.ready_replicas,
                "tier": m.tier,
                "effectiveWeight": m.effective_weight,
                "problem": m.problem,
            }
            for m in view.members
        ],
        "computed": view.computed,
        "live": view.live,
        "result": view.result,
        **({"error": view.error} if view.error else {}),
    }
