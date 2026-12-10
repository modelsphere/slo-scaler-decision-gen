# slo-scaler-decision-gen

Decides how many replicas each LLM inference service should be running, and
publishes that as a list over HTTP. It does not scale anything itself — an
operator reads `GET /decisions` and acts on it.

The split is deliberate. Sizing is the part with the interesting rules (SLO
thresholds, cooldowns, a finite GPU pool to share out), and keeping it in a
process that only reads makes it something you can interrogate: point curl at it
and see exactly what it thinks, without anything moving.

```
  LLMSLORequirement CRs ─┐
  JobSLORequirement CRs ─┤
  Kubernetes workloads ──┼─▶ slo-scaler-decision-gen ─▶ GET /decisions ─▶ operator
  Prometheus signals ────┤         (60s tick)       │
  ModelFleet CRs ────────┘                          └─▶ ModelFleet spec.trafficPolicy (SSA)
```

## What it decides on

Every tick (60s by default) it rebuilds the whole picture and re-derives every
service's replica count from scratch — no deltas, ever. A delta has an implicit
base, and disagreeing about that base is the bug class this design refuses to
have.

The inputs are:

- **`LLMSLORequirement` / `JobSLORequirement` CRs** — the target: which
  thresholds matter for this service, and its `[min, max]` bounds. The bounds are
  the CR's authority; proposals are clamped to them and nothing else may widen
  them. A service with no maximum is treated as opting out entirely rather than
  as unbounded.
- **Live signals from Prometheus** — the evidence that a threshold is being
  violated, or has been comfortably met long enough to scale back down.
  PD scaling needs the per-role replica series from bodylog-exporter 0.2.13 or
  newer; without them a `pdengine` service holds at its committed shape.
- **Kubernetes state** — what is actually running, where it is placed, and how
  much pool capacity is left. Replica counts come from the workload rather than
  from anything this process remembers, so a hand-edited Deployment is seen, not
  overwritten from a stale ledger.

Sizing rules are applied top-down, first match wins, and are a pure function of
their arguments — no clock, no state, no environment. Cooldown and comfort reach
them as plain booleans, decided elsewhere, so a rule cannot accidentally depend
on when it ran.

### Job sizing (J1a / J1b / J1c)

A `JobSLORequirement` is sized on queue depth per ready replica against its
`queue.maxDepth`. Its three rules are the job counterparts of the LLM rules
R1a / R1b / R1c. With `ratio = depth / ready / maxDepth` and
`step = max(1, ceil(ready × SCALE_UP_STEP_FRAC))`:

| Rule | When | Gate | Target |
|---|---|---|---|
| J1a `rjob-surge` | VIOLATED and `ratio ≥ JOB_SURGE_MIN_RATIO` | none | `min(ready + floor(ratio) × step, ceil(JOB_SURGE_CAP × ready))`, at least `ready + 1` |
| J1b `rjob-step-up` | any VIOLATED | `SCALE_UP_COOLDOWN_S` | `ready + step` |
| J1c `rjob-shed` | all COMFORTABLE | down-cooldown + comfort | `ready − ceil(ready × SCALE_DOWN_STEP_FRAC)`, min 1 off |

J1a has no cooldown, like R1a. It is sized off ready replicas and capped at
twice that, so during a ramp it can re-fire as pods become Ready, but
committed never runs more than `JOB_SURGE_CAP`× ahead of what is up, and the
surge stops once depth per replica falls under `JOB_SURGE_MIN_RATIO ×
maxDepth`. While a shed is still draining (ready > committed) a surge is held
(`freeze-in-drain`) until the drain finishes, as R1a is. There is no evidence
floor: smooth the depth in the CR's
`queue.promql` (for example `max_over_time(...[2m])`) if a single scrape
spike should not double the service.

After every service has a proposal, a global allocator hands out the finite pool.
That stage is pure too: same inputs, same allocation.

## Running it

```bash
make dev     # editable install with test extras
make test    # 315 tests, no cluster and no Prometheus needed
make run     # against your current kubeconfig
```

Nothing but the Kubernetes and Prometheus clients is required at runtime; the
tests need neither.

In a cluster:

Deploy via the `llm-slo-decision-gen` Helm chart. The chart owns the
ClusterRole, the Deployment, and the ServiceAccount for this process —
this repository only builds the image. Released images are published to
Docker Hub as `4pdosc/llm-scaler-decision-gen:<version>`.

RBAC is read-only with one exception: this process writes one field,
`ModelFleet.spec.trafficPolicy`, by Server-Side Apply under field manager
`decision-gen`, and only when `TRAFFIC_POLICY_MODE=apply`. That needs `patch`
on `modelfleets.routing.modelsphere.dev`. Nothing else is ever written.

## ModelFleet traffic policy (v0)

A model served on several GPU types is a `ModelFleet`: one member per GPU
type, behind one model name. The gateway splits each request across members
by tier and weight. The console owns the fleet's spec, autoconfig owns its
status, and decision-gen owns `spec.trafficPolicy`.

Each tick, after `/decisions` is published, decision-gen:

1. lists every ModelFleet;
2. resolves each member through `spec.members[].backend.serviceRef`
   (`<namespace>/<serviceId>`, both parts required) to its workload, GPU pool
   and committed replicas, with the same lookup scaling uses. ModelRoutes are
   not read; a member without `serviceRef` is unresolved;
3. computes the v0 policy: every member in tier 0, weight proportional to
   committed replicas, in whole percent summing to 100 (a member with
   replicas gets at least 1);
4. on fleets annotated `decision-gen.modelsphere.dev/traffic-policy: managed`,
   and only in `apply` mode, applies it.

A write is skipped when the policy routes the same as the live one (only
name, tier and weight count; each write is a gateway config push). The fleet
is held, with nothing written, while any member is unresolved, all replicas
are 0, or `status.observedGeneration` is behind `metadata.generation`. A
conflict with another field manager is reported, never forced. Removing the
annotation releases the field and the fleet returns to an even split.
`members[].disabled` and `defaultMember` are never touched.

Run exactly one decision-gen per cluster: two processes under one field
manager overwrite each other's policy.

`GET /fleets` shows, per fleet, the resolved members, the computed and live
policies, and the result of the last tick (`written`, `unchanged`,
`held: …`, `conflict: …`, `dry-run: would write`, `not-managed`, …).

## HTTP surface

| Method | Path | Purpose |
|---|---|---|
| GET | `/decisions` | the current decision list |
| GET | `/healthz` | liveness |
| GET | `/readyz` | readiness |
| GET | `/fleets` | ModelFleet view and traffic-policy results; unready until the first tick, like `/decisions` |

`/decisions` and `/readyz` both stay unready until the controller has completed a
real tick. Serving the boot placeholder as though it were data looks exactly like
"every service should have zero replicas", which is the one wrong answer that a
consumer would act on immediately.

```json
{
  "apiVersion": "llmscaling.inference.x-k8s.io/v1alpha1",
  "decisions": [
    {"namespace": "modelforge", "serviceId": "kimi", "replicas": {"active": 3}}
  ]
}
```

The wire format lives in exactly one function, so changing it is a one-file diff
that cannot pass review unnoticed.

## Configuration

All by environment variable:

| Variable | Default | |
|---|---|---|
| `PORT` | `8080` | HTTP listener |
| `TICK_SECONDS` | `60` | how often the whole picture is rebuilt |
| `PROM_URL` | `http://kube-prometheus-stack-prometheus.monitoring:9090` | where the signals come from |
| `PROM_TIMEOUT_S` | `5` | per-query timeout |
| `DEFAULT_GPU_POOL` | unset | pool for a workload with no GPU-product pin; unset means the cluster's largest pool with a schedulable GPU, counting GPUs on all its nodes |
| `LOG_STALE_S` | `90` | every LLM service holds while the request log is older than this, read from `max(bodylog_exporter_last_ts_seconds)`, or while that series is missing |
| `JOB_SURGE_MIN_RATIO` | `2.0` | J1a: depth per replica, as a multiple of `maxDepth`, at which a job scales up without waiting for the cooldown |
| `JOB_SURGE_CAP` | `2.0` | J1a: target ceiling, as a multiple of the ready count |
| `TRAFFIC_POLICY_MODE` | `dry-run` | `off`: no fleet reads. `dry-run`: compute and show on `/fleets`, never write. `apply`: write opted-in fleets. Any other value stops the process at startup |
| `LOG_LEVEL` | `INFO` | applies to this process only — the Kubernetes client dumps whole HTTP bodies at DEBUG and is capped at WARNING regardless |

## Building the image

```bash
docker build -t decision-gen:latest .
```

The base image and the PyPI index are build args, so a build that cannot reach
Docker Hub or PyPI can point them elsewhere:

```bash
docker build \
  --build-arg BASE_IMAGE=my-registry/python:3.12-slim \
  --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple .
```

## Layout

| Module | |
|---|---|
| `controller.py` | the tick driver, and the only writer of the served snapshot |
| `serviceview.py` | per-service state machine |
| `triggers.py` | the sizing rules — pure |
| `planner.py` | global allocation across the pool — pure |
| `thresholds.py` | what counts as a violation, and what counts as comfortable |
| `direction.py` | reconciles the ledger against what is physically there |
| `signals.py` | the Prometheus client, and the only place PromQL lives |
| `slo_store.py` | in-memory cache of the SLO CRs, kept current by a watch |
| `k8s_state.py` | workload resolution, placement, pool capacity |
| `snapshot.py` | the `/decisions` wire format |
| `fleet.py` | ModelFleet resolution and the v0 traffic policy; the only code that writes to the cluster |
| `server.py` | read-only HTTP handlers over the snapshot |

The one-owner-per-concern arrangement is load-bearing: every PromQL string is in
`signals.py`, every wire-format decision is in `snapshot.py`, and the pure
modules have no way to reach a clock or the environment.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
