"""Entry point. Wires the four collaborators and starts both threads.

Process layout:
  - controller thread: 60s ticker, owns writes to the decision snapshot
  - HTTP thread:       read-only handlers over the snapshot
  - the controller thread also runs the ModelFleet step after each publish
    (fleet.py), the only code that writes to the cluster
"""

import logging
import os

from kubernetes import config as kube_config
from kubernetes.config.config_exception import ConfigException

from decision_gen.controller import Controller
from decision_gen.fleet import FleetManager
from decision_gen.k8s_state import K8sState
from decision_gen.server import serve
from decision_gen.signals import Signals
from decision_gen.slo_store import SLOStore


def env_int(name, default):
    return int(os.environ.get(name, default))


def _configure_logging():
    """Apply LOG_LEVEL to our loggers only. Third-party libraries spew
    raw response bodies at DEBUG (kubernetes.client.rest dumps the full
    HTTP body of every API call), which buries our own logs. Cap them
    at WARNING so their errors still surface."""
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    for name in ("kubernetes", "urllib3", "requests"):
        logging.getLogger(name).setLevel(logging.WARNING)


def main():
    _configure_logging()
    log = logging.getLogger("decision_gen")

    port = env_int("PORT", 8080)
    tick_seconds = env_int("TICK_SECONDS", 60)

    # Kubernetes client config. In-cluster when running as a pod;
    # fall back to local kubeconfig for `make run` development.
    try:
        kube_config.load_incluster_config()
        log.info("kubernetes: using in-cluster config")
    except ConfigException:
        kube_config.load_kube_config()
        log.info("kubernetes: using local kubeconfig")

    slo = SLOStore()                                    # llmslorequirements
    slo_job = SLOStore(plural="jobslorequirements")     # jobslorequirements
    k8s = K8sState()
    # Fail at startup on a typo: a mode we don't recognise must never be
    # read as "apply" or silently as "off".
    fleets = FleetManager(
        mode=os.environ.get("TRAFFIC_POLICY_MODE", "dry-run"),
        custom_api=k8s._custom_api,
        resolve_placement=k8s.resolve_placement,
    )
    log.info("traffic policy mode: %s", fleets.mode)
    signals = Signals(
        base_url=os.environ.get(
            "PROM_URL",
            "http://kube-prometheus-stack-prometheus.monitoring:9090",
        ),
        timeout_s=env_int("PROM_TIMEOUT_S", 5),
    )
    controller = Controller(
        slo=slo, k8s=k8s, signals=signals, tick_seconds=tick_seconds,
        slo_job=slo_job, fleets=fleets,
    )

    try:
        slo.start()             # bg CR watch thread (llm)
        slo_job.start()         # bg CR watch thread (job)
        controller.start()      # bg ticker thread
        # ready gates /readyz (kube endpoints) and /decisions (direct hits)
        # on "controller has attempted a real tick" — serving the boot
        # placeholder as if it were data is the empty-decisions bug.
        serve(port=port, snapshot=controller.snapshot, ready=controller.ready,
              fleets=fleets.snapshot, fleets_ready=fleets.ready)
    finally:
        controller.stop()
        slo.stop()
        slo_job.stop()
        log.info("shutting down")


if __name__ == "__main__":
    main()
