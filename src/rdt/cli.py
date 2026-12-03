"""Command-line entry point: ``rdt info``, ``rdt run`` (one process) and ``rdt twin`` / ``rdt replay``
(separate processes over MQTT)."""

from __future__ import annotations

import argparse
import logging
import time
from datetime import timedelta

from rdt.config import load_config


def _info(args: argparse.Namespace) -> None:
    from rdt.data import load_model_table, load_sensors

    cfg = load_config(args.config)
    sensors = load_sensors(cfg.data_dir)
    table = load_model_table(cfg.data_dir)
    print(f"Data dir: {cfg.data_dir}")
    print(sensors.groupby(["station", "type", "tier"]).size().rename("sensors").to_string())
    print()
    print(table.groupby(["station", "period"])["sample_time_utc"].agg(["count", "min", "max"]).to_string())


def _run(args: argparse.Namespace) -> None:
    from rdt.runtime import build_system

    cfg = load_config(args.config)
    # With the dashboard, the replay is computed as fast as possible and the dashboard's day viewer sets the
    # pace (play / pause / step); without it, the config speed applies. --speed overrides both.
    default = "config" if args.no_dashboard else None
    speed = default if args.speed is None else (None if args.speed <= 0 else args.speed)
    system = build_system(cfg, speed=speed)

    if args.no_dashboard:
        t0 = time.monotonic()
        n = system.replayer.run()
        print(f"Replayed {n} messages in {time.monotonic() - t0:.1f}s")
        _print_summary(system)
        return

    system.replayer.start()
    _serve_dashboard(system, system.replayer.finished.is_set, cfg.dashboard.host)


def _twin(args: argparse.Namespace) -> None:
    from rdt.processes import connect, start_twin

    cfg = load_config(args.config)
    broker = connect(cfg, args.mqtt_host, owns_status="twin")
    system, progress = start_twin(cfg, broker)
    if args.no_dashboard:
        progress.wait()
        print(f"Received {broker.received} messages")
        _print_summary(system)
        broker.close()
        return
    _serve_dashboard(system, progress.finished, args.dashboard_host or cfg.dashboard.host)


def _replay(args: argparse.Namespace) -> None:
    from rdt.processes import connect, run_replay

    cfg = load_config(args.config)
    speed = "config" if args.speed is None else (None if args.speed <= 0 else args.speed)
    broker = connect(cfg, args.mqtt_host)
    t0 = time.monotonic()
    n = run_replay(cfg, broker, speed, args.ready_timeout)
    broker.close()
    print(f"Published {n} messages in {time.monotonic() - t0:.1f}s (including waiting for the twin)")


def _print_summary(system) -> None:
    """Per-station accuracy, latest quality assessment and class scores after a headless replay."""
    cfg = system.cfg
    for station in (s.id for s in system.network.modelled_stations()):
        print(f"{station}: {len(system.store.estimates(station))} estimates, "
              f"{len(system.store.comparisons(station))} lab comparisons")
        from rdt.dashboard.text import reference_name, scoreboard_rows
        for row in scoreboard_rows(system.store.comparisons(station), cfg.softsensor.metals,
                                   reference_name(cfg.softsensor.reference)):
            print("   " + " | ".join(f"{k}: {v}" for k, v in row.items()))
        q = system.store.quality(station)
        if q:
            last = q[-1]
            print(f"   quality {last.time_utc:%Y-%m-%d}: most likely '{last.most_likely('water')}' "
                  f"(clay {last.lutum_pct:.0f}%, organic matter {last.om_pct:.0f}%); P(allowed): "
                  + ", ".join(f"{k} {v:.0%}" for k, v in last.allowed.items()))
        _print_class_scores(system.store.class_comparisons(station))
    print(f"Alerts: {len(system.store.alerts(limit=10_000))}")


def _serve_dashboard(system, replay_finished, host: str) -> None:
    """Run the dashboard on the twin's state store (blocking)."""
    from rdt.dashboard import create_app
    from rdt.sampling import UncertaintyPolicy

    cfg = system.cfg
    app = create_app(system.store, system.network, cfg.softsensor.metals, system.quality, cfg.dashboard.refresh_ms,
                     units={sid: info.unit for sid, info in system.catalog.items()},
                     features=tuple(cfg.softsensor.features), reference=cfg.softsensor.reference,
                     property_window=cfg.quality.property_window,
                     sampling=UncertaintyPolicy(cfg.sampling.confidence, timedelta(days=cfg.sampling.max_gap_d)),
                     replay_start=cfg.periods.replay_start.to_pydatetime(),
                     replay_finished=replay_finished)
    app.run(host=host, port=cfg.dashboard.port, debug=False)


def _print_class_scores(comparisons) -> None:
    """Water-bed class scores against the lab samples (rdt/monitoring/classes.py)."""
    from rdt.monitoring.classes import SCORED, score_class_comparisons

    labels = {"live": "twin", "own_properties": "twin with sample's own lutum/OM", "reference": "reference"}
    for which, field in SCORED.items():
        if all(getattr(c, field) is None for c in comparisons):
            continue
        s = score_class_comparisons(comparisons, which)
        print(f"   class vs lab ({labels[which]}): {s['n']} samples, Brier {s['brier']:.3f}, "
              f"accuracy {s['accuracy']:.0%}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="rdt", description="River Digital Twin")
    parser.add_argument("--config", default=None, help="YAML config (default: config/default.yaml)")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Summarise the dataset").set_defaults(func=_info)

    run = sub.add_parser("run", help="Replay data through the twin (with dashboard by default)")
    run.add_argument("--speed", type=float, default=None,
                     help="Simulated seconds per wall second (0 = as fast as possible). Default: as fast as possible "
                          "with the dashboard (its day viewer sets the pace), replay.speed from config without")
    run.add_argument("--no-dashboard", action="store_true", help="Run headless and print a summary")
    run.set_defaults(func=_run)

    mqtt_host_help = "MQTT broker host (default: broker.mqtt.host in the config)"
    twin = sub.add_parser("twin", help="Run the twin on an MQTT broker and wait for `rdt replay` "
                                       "(with dashboard by default)")
    twin.add_argument("--mqtt-host", default=None, help=mqtt_host_help)
    twin.add_argument("--no-dashboard", action="store_true",
                      help="Run headless: wait for the replay to finish and print a summary")
    twin.add_argument("--dashboard-host", default=None,
                      help="Address the dashboard listens on (default: dashboard.host in the config)")
    twin.set_defaults(func=_twin)

    replay = sub.add_parser("replay", help="Publish the replay window to an MQTT broker once `rdt twin` is ready")
    replay.add_argument("--mqtt-host", default=None, help=mqtt_host_help)
    replay.add_argument("--speed", type=float, default=None,
                        help="Simulated seconds per wall second (0 = as fast as possible; default: replay.speed)")
    replay.add_argument("--ready-timeout", type=float, default=600.0,
                        help="Seconds to wait for the twin to report ready (default: 600)")
    replay.set_defaults(func=_replay)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
