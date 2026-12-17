"""CLI entrypoint for quantized-weight-outlier-scanner."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

from .core import OutlierScanError, ScanConfig, scan_quantization_outliers


def _demo_payload() -> dict:
    return {
        "quant_format": "int4",
        "config": {"bits": 4, "group_size": 4, "crest_threshold": 2.2, "kurtosis_threshold": 1.5},
        "weights": [
            [0.11, -0.09, 0.08, 9.2],
            [-0.10, 0.12, -0.06, -0.11],
            [0.08, -0.07, 0.09, 0.10],
            [-0.09, 0.10, -0.05, 0.09],
            [0.10, -0.11, 0.07, -0.08],
            [-0.12, 0.08, -0.09, 0.07],
        ],
        "activations": [
            [0.5, 0.4, 0.6, 18.0],
            [0.4, 0.5, 0.5, 16.5],
        ],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="quantized-weight-outlier-scanner",
        description="Scan weight and activation tensors for INT4/FP8 quantization outlier channels.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in outlier channel scan demo.")
    parser.add_argument("--input", type=str, help="Path to JSON file containing weights and optional activations.")
    parser.add_argument("--format", type=str, default="int4", choices=["int4", "int8", "fp8"], help="Quantization format.")
    parser.add_argument("--group-size", type=int, help="Override integer group size.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    args = parser.parse_args(argv)

    if not args.demo and not args.input:
        parser.error("Provide --demo or --input <path>.")

    payload = json.loads(Path(args.input).read_text(encoding="utf-8")) if args.input else _demo_payload()
    cfg_raw = dict(payload.get("config", {}))
    if args.group_size is not None:
        cfg_raw["group_size"] = args.group_size
    qfmt = payload.get("quant_format", args.format)

    try:
        report = scan_quantization_outliers(
            payload["weights"],
            activations=payload.get("activations"),
            config=ScanConfig(**cfg_raw),
            quant_format=qfmt,
        )
    except (OutlierScanError, KeyError, TypeError) as exc:
        print(f"Outlier scan error: {exc}")
        return 2

    if args.as_json:
        print(json.dumps(asdict(report), indent=2))
    else:
        print(
            f"Format={report.quant_format} Channels={report.channels} "
            f"| MeanSQNR={report.mean_sqnr_db:.2f}dB MinSQNR={report.min_sqnr_db:.2f}dB "
            f"| Flagged={list(report.flagged_channels)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
