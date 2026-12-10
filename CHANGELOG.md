# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Release tags have
no `v` prefix; each tag publishes the image
`4pdosc/llm-scaler-decision-gen:<version>`.

## [Unreleased]

## [0.9.0] - 2026-12-10

### Upgrade notes
- Reading ModelFleets needs `get`/`list`/`watch` on
  `modelfleets.routing.modelsphere.dev`, and `TRAFFIC_POLICY_MODE=apply` also
  needs `patch`: chart `llm-slo-decision-gen` 0.4.0 or newer grants them.
  Without them the default `dry-run` logs a 403 and `/fleets` reports the
  error; scaling decisions are unaffected.
- Every LLM service now holds while the request log is stale or its freshness
  series is missing (see Fixed). Every bodylog-exporter release exports
  `bodylog_exporter_last_ts_seconds`, but a cluster whose Prometheus does not
  scrape the exporter holds every LLM service at its committed count.

### Added
- ModelFleet traffic policy, v0 (#18). Each tick, after `/decisions` is
  published, decision-gen reads every `ModelFleet`
  (`routing.modelsphere.dev/v1alpha1`), resolves each member through
  `spec.members[].backend.serviceRef` (`<namespace>/<serviceId>`) to its
  workload, GPU pool and committed replicas, and serves the result on
  `GET /fleets`. On fleets annotated
  `decision-gen.modelsphere.dev/traffic-policy: managed` it writes
  `spec.trafficPolicy`: every member in tier 0, with weight proportional to
  committed replicas, in whole percent summing to 100. The write is a Server-Side Apply of
  that field only, under field manager `decision-gen`, never forced. It is
  sent only when a member's tier or weight changes, and is held while any
  member is unresolved, all replicas are 0, or autoconfig has not observed
  the last change. Removing the annotation releases the field. No scaling
  decision changes.
- Job surge, J1a `rjob-surge` (#22). A job whose queue depth per ready
  replica is at least `JOB_SURGE_MIN_RATIO` (2) × `maxDepth` scales up without
  waiting for the up-cooldown, like R1a on the LLM path: `N = floor(ratio)`
  steps of `max(1, ceil(ready × SCALE_UP_STEP_FRAC))`, target capped at `JOB_SURGE_CAP` (2)
  × ready. Below the ratio, `rjob-step-up` keeps its 15-min cooldown. The job
  rules are now documented as J1a / J1b / J1c, the counterparts of R1a / R1b /
  R1c; the rule strings are unchanged apart from the new `rjob-surge`.
- `TRAFFIC_POLICY_MODE` (`off` | `dry-run` | `apply`, default `dry-run`).
  An unknown value stops the process at startup. Writing needs `patch` on
  `modelfleets`, in addition to `get`/`list`/`watch`.

### Fixed
- A ramp-up stuck on pods that never become Ready no longer pins the service
  at its committed count forever (#20). While ready < committed, a shed
  (`r1c-shed` / `rjob-shed`) now passes with reason `shed-in-ramp`: one step
  off committed, never below the ready count (per role on pdengine), so only
  the not-ready surplus comes off and a short dip in ready pods can't turn
  one step into a big cut. The shed gates already keep this out of a normal
  ramp. A step-up below committed still freezes (`freeze-ramp-up`).
- A tick with a missing signal (a missing series, or a stale request log)
  pauses the scale-down comfort streak instead of restarting it: the gap is
  not counted as comfort, and the comfort before it is kept. A violated or
  grey verdict still restarts it. Before, a cluster that went quiet for more
  than `LOG_STALE_S` at least once every `SCALE_DOWN_COMFORT_S` never shed.
- The SLO CR's `[min, max]` is respected on every row `/decisions` serves.
  A tick that skipped a service served its last count whatever the CR now
  said: a service resumed from `min = max = 0` stayed at 0 while its
  workload had no ready replicas, and a suspend or a lowered max did not
  apply while `replicas_ready` was missing, the workload could not be
  read, or the tick failed. Bounds are now applied to every live service
  at the start of each tick, a failed tick republishes those values, and
  a row still outside its bounds is omitted with an error log.
- A dead request-log pipeline no longer reads as an idle service. With the
  log listener down and its exporter up, every bodylog series went flat:
  quiet services shed to their minimum (TTFT/OTPS read `no_traffic`, which
  counts as comfort) and any 429s drove R1a to the maximum (the request
  rate behind the rejection ratio clamped to 0.001, so rej read ~9000).
  Each tick now reads `time() - max(bodylog_exporter_last_ts_seconds)` once
  and every LLM service holds while it exceeds `LOG_STALE_S` (default 90s)
  or is missing, logging `hold-missing-signal log:stale=<N>s` and
  restarting its comfort streak. Job services are unaffected (#14).
- A pdengine service whose shape cannot be walked into its CR window is
  no longer compressed to 1p1d when that is below the window's min; it is
  omitted. The bounds fix also applies on ticks with no physical data.

## [0.8.1] - 2026-11-04

### Fixed
- `replicas_ready` reads only `role=~"|router"`. bodylog-exporter 0.2.13 splits
  a PD release's series by role, so the unfiltered query returned
  max(router, prefill, decode). A replica-typed CR on a DisaggregatedSet then
  read as permanently in drain and could not scale up. Upgrade to this release
  before upgrading the exporter; it also works against older exporters.
- A workload with no GPU-product pin is booked against the cluster's largest
  pool that has a schedulable GPU, by GPUs, not always H100. On a cluster with
  no H100 it was booked against a pool with no capacity and could not grow.
  **On a mixed cluster whose largest pool is not H100, unpinned services move
  to that pool on upgrade.** Set `DEFAULT_GPU_POOL` to keep a fixed pool; it
  still wins, and now follows the H800 alias like every other pool name.
- A GPU-product `nodeSelector` counts as a pin; only node affinity did before.
- An unpinned LWS leader or worker, or DisaggregatedSet role, follows its pinned
  siblings instead of making the workload unmanageable.

### Changed
- PD engine scaling is live on a cluster running bodylog-exporter 0.2.13 or
  newer (chart `bodylog-exporter` 0.3.6, which grants `list` on
  leaderworkersets): pdengine services stop holding at
  `hold-pd-no-role-physical` and scale on their SLOs. The 0.8.0 notes below
  predate that exporter: it has no unlabelled total for a PD release, whose
  service-level series is `role="router"`.

## [0.8.0] - 2026-11-01

### Added
- CI on every pull request and push to `main`: the pytest suite, plus a gate
  for the license text and committed credentials.
- Dependabot for the pip dependencies and the GitHub Actions.
- `NOTICE`.
- DisaggregatedSet (PD-disagg) workload support. `resolve_placement` now
  checks for a `disaggregatedsets.disaggregatedset.x-k8s.io` CR named after
  the service before falling through to LWS / StatefulSet / Deployment.
  The DS bundle is a single scaling unit: `spec_replicas` reads the
  top-level `spec.slices`, and `gpus_per_replica` is the per-slice GPU
  cost summed over roles (`role.replicas × leaderWorkerTemplate.size ×
  per-pod GPUs`). CPU-only roles (e.g. a router folded into the DS)
  contribute zero. The new `Placement.members` field lists the member
  workloads for log tracing. Reading the DS requires `get/list/watch` on
  `disaggregatedsets.disaggregatedset.x-k8s.io` — RBAC is owned by the
  deployment chart.
- PD engine scaling for CRs whose `maximumDeployment.type` is `pdengine`
  (bounds in engines, not bundle replicas).
  - A pdengine row in `/decisions` carries `shape.pd` alongside
    `replicas.active` (the live `spec.slices`, which the autoscaler
    never moves). The block pairs the committed per-slice prefill
    and decode engine counts with the `liveReplicas` the DS spec is
    currently running.
  - The signal→role policy maps ttft violations to prefill growth,
    otps violations to decode growth, rejection spikes to both roles at
    the same multiplier, and a comfort shed to whichever role has the
    larger SLO-margin; bounds violations are corrected at the live
    P:D ratio (grow → ceil, shrink → floor, residual walked one
    engine at a time, ties to decode).
  - Physical engine counts come from
    `bodylog_service_replicas_ready{..., role="prefill"|"decode"}`
    once llm-openresty#26 adds the `role` label (an additional
    series; the unlabelled total stays). Every other signal —
    ttft, otps, rejection, request / rejection counts — stays
    service-level.
  - Inert until llm-openresty#26: without the `role` label the PD
    branch holds at `hold-pd-no-role-physical` instead of freezing
    blind — the per-role direction freeze can't see ramps/drains
    otherwise. Boot-seed committed values still appear on the wire.
  - Bounds violations are corrected at the live P:D ratio through
    the same-ratio walk; there is no separate "compress to (1p,1d)"
    path for small windows. A window too small to fit one engine
    per role (per-slice `max < 2`) omits the service — emitted
    as `hold-pdengine-bounds`.
  - A CR whose `type` flips between `replica` and `pdengine`
    reseeds the ledger from the placement rather than crash —
    `serviceview.reset_committed` drops the foreign-currency value,
    and the next tick boots from the workload's own shape.
  - pdengine growth is booked against the pool's *leftover* after
    replica services have been scheduled by the cross-service
    planner (which is untouched here); the PD branch never
    preempts a replica service's want. Sheds always land.

### Changed
- GitHub Actions pinned to commit SHAs.
- The README says where the released image is published.
- **Breaking:** removing `maximumDeployment` from a listed service's CR drops the
  service from `/decisions` on the next tick, instead of freezing it
  at its last committed count. Adding `maximumDeployment` back
  re-lists the service from a fresh boot seed (cooldowns restarted).
  Prior behavior kept the service listed at its last count, which
  read as "the scaler is still holding this" to consumers;
  llm-operator treats a missing row as "hold replicas, mark
  ScalingActive=False" and hands control back to the CR author.
  Replica and pdengine services behave the same way here.

### Fixed
- Per-pod GPU accounting is now the *sum* of container
  `nvidia.com/gpu` limits, not the max. PD-colocate pods (prefill +
  decode engine containers sharing one pod, each requesting its own
  slice of the node's GPUs) now bill their full footprint. Single-
  container workloads are unaffected (`max == sum`).

### Removed
- The internal GitLab pipeline (`.gitlab-ci.yml`).
- `config/manager/manager-unstable.yaml`, an internal canary deployment that
  pulled from an internal registry. `config/manager/manager.yaml` is unchanged.
- The whole `config/` directory (`rbac/rbac.yaml` and `manager/manager.yaml`).
  The ClusterRole and Deployment are owned by the deployment Helm chart;
  the in-repo copies had drifted out of sync and an `kubectl apply` against
  them would silently revert chart-managed RBAC.

## [0.7.0] - 2026-09-25

### Added
- Release workflow: a version tag builds the image for linux/amd64 and
  linux/arm64 and pushes it to Docker Hub. A prerelease tag does not move
  `latest`.

### Changed
- **Breaking:** the SLO requirement CRs are read from the API group
  `inference.modelsphere.dev` instead of `inference.x-k8s.io`, and the RBAC in
  `config/rbac/rbac.yaml` follows. The `/decisions` document keeps its
  `apiVersion` (`llmscaling.inference.x-k8s.io/v1alpha1`).
- Project URLs point at the `modelsphere` GitHub organization.

## [0.6.0] - 2026-09-21

First tagged release.

### Added
- The decision generator: every tick (60s by default) it rebuilds replica
  decisions from `LLMSLORequirement` CRs, Prometheus signals and Kubernetes
  state, shares a finite GPU pool out across services, and serves the result
  at `GET /decisions`, with `/healthz` and `/readyz`.
- `JobSLORequirement` support: queue-depth-driven scaling for job workloads,
  alongside the LLM services.
- A service whose CR has no maximum is treated as opting out and skipped.
- Apache-2.0 `LICENSE` and an English README.
- The Dockerfile's base image and PyPI index are build args that default to
  the public ones.

[Unreleased]: https://github.com/modelsphere/slo-scaler-decision-gen/compare/0.9.0...HEAD
[0.9.0]: https://github.com/modelsphere/slo-scaler-decision-gen/compare/0.8.1...0.9.0
[0.8.1]: https://github.com/modelsphere/slo-scaler-decision-gen/compare/0.8.0...0.8.1
[0.8.0]: https://github.com/modelsphere/slo-scaler-decision-gen/compare/0.7.0...0.8.0
[0.7.0]: https://github.com/modelsphere/slo-scaler-decision-gen/compare/0.6.0...0.7.0
[0.6.0]: https://github.com/modelsphere/slo-scaler-decision-gen/releases/tag/0.6.0
