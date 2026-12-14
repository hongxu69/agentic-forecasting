"""Build weekly series from a signal-discovery spec set and register them for ``data.py``.

Reads a spec-set JSON written by the signal-discovery agent (or by hand), builds
each signal over the full history with ``SignalBuilder`` (point-in-time: each
week uses only its own filing and earlier ones), and writes, under
``data/h41_rag/signals/``:

* ``signal_<name>.parquet`` -- ``timestamp`` (H.4.1 statement Wednesday), ``value``;
  the same shape as the Phase A/B series, so ``data.py`` applies the same
  release-day timing and one-business-day lag;
* ``manifest.json`` -- one entry per series id (``signal_<name>_l1b``) with its
  description, units and the spec it came from. ``data.py``'s
  ``discovered_signal_specs()`` reads it; request a signal by passing its series
  id in ``covariate_series_ids``.

Building replaces a signal's entry when the name repeats; ``--clear`` empties
the folder first.

Usage (nested venv)::

    .venv/Scripts/python.exe src/baa10y_forecasting/rag/build_signal_series.py --specs <spec_set.json> [--clear]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from baa10y_forecasting.rag.paths import signals_dir  # noqa: E402
from baa10y_forecasting.rag.signal_builder import SignalBuilder  # noqa: E402
from baa10y_forecasting.rag.signal_specs import SignalSpecSet, series_id_for  # noqa: E402


MANIFEST = "manifest.json"


def load_spec_set(path: Path) -> SignalSpecSet:
    """Accept either a bare spec set or a discovery-run record (``{"spec_set": ..., "run": ...}``)."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return SignalSpecSet.model_validate(payload.get("spec_set", payload))


def build_signals(
    spec_set: SignalSpecSet, out_dir: Path, builder: SignalBuilder | None = None, source: str = ""
) -> dict:
    builder = builder or SignalBuilder()
    manifest_path = out_dir / MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    for spec in spec_set.specs:
        frame = builder.build(spec)
        stem = f"signal_{spec.name}"
        frame[["timestamp", "value"]].to_parquet(out_dir / f"{stem}.parquet", index=False)
        manifest[series_id_for(spec.name)] = {
            "parquet_stem": f"signals/{stem}",
            "description": f"{spec.description} (discovered signal, H.4.1, lagged 1 business day)",
            "units": spec.units,
            "discovery_cutoff": spec_set.cutoff.isoformat(),
            "spec_source": source,
            "spec": spec.model_dump(mode="json"),
        }
        print(
            f"  {series_id_for(spec.name)}: {len(frame)} weeks, "
            f"{frame['timestamp'].min().date()} to {frame['timestamp'].max().date()}"
        )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--specs", type=Path, required=True, help="spec-set or discovery-run JSON")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--clear", action="store_true", help="remove previously built signals first")
    args = parser.parse_args(argv)

    out_dir = args.out_dir or signals_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.clear:
        for old in [*out_dir.glob("signal_*.parquet"), out_dir / MANIFEST]:
            old.unlink(missing_ok=True)
    spec_set = load_spec_set(args.specs)
    print(f"Building {len(spec_set.specs)} signals (discovered with cut-off {spec_set.cutoff}) into {out_dir}")
    manifest = build_signals(spec_set, out_dir, source=args.specs.name)
    print(f"Manifest now lists {len(manifest)} signals: {', '.join(sorted(manifest))}")


if __name__ == "__main__":
    main()
