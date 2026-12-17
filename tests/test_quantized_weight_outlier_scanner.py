"""Unit tests for quantized_weight_outlier_scanner."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from quantized_weight_outlier_scanner import (
    OutlierScanError,
    ScanConfig,
    quantize_dequantize_group_int,
    scan_quantization_outliers,
)
from quantized_weight_outlier_scanner.cli import main


class TestQuantizedWeightOutlierScanner(unittest.TestCase):
    def test_uniform_channels_not_flagged(self) -> None:
        weights = [
            [0.10, -0.10],
            [-0.10, 0.10],
            [0.10, -0.10],
            [-0.10, 0.10],
        ]
        rep = scan_quantization_outliers(weights, config=ScanConfig(group_size=4))
        self.assertEqual(rep.flagged_channels, ())
        self.assertGreater(rep.min_sqnr_db, 15.0)

    def test_injected_outlier_channel_is_flagged(self) -> None:
        weights = [
            [0.10, 12.0],
            [-0.10, -0.05],
            [0.09, 0.04],
            [-0.08, -0.03],
            [0.11, 0.02],
            [-0.09, -0.01],
            [0.10, 0.02],
            [-0.10, -0.02],
        ]
        acts = [[0.4, 25.0], [0.5, 22.0]]
        rep = scan_quantization_outliers(
            weights,
            activations=acts,
            config=ScanConfig(group_size=8, crest_threshold=2.2, kurtosis_threshold=2.0),
        )
        self.assertIn(1, rep.flagged_channels)
        self.assertIn("heavy_tail_kurtosis", rep.channel_stats[1].flag_reasons)
        self.assertIn("activation_outlier", rep.channel_stats[1].flag_reasons)

    def test_smoothquant_scale_migrates_activation_outlier(self) -> None:
        weights = [[0.10, 0.10], [-0.10, -0.10], [0.10, 0.10], [-0.10, -0.10]]
        acts = [[0.4, 25.0], [0.5, 22.0]]
        rep = scan_quantization_outliers(weights, activations=acts, config=ScanConfig(group_size=4))
        self.assertGreater(rep.channel_stats[1].smoothquant_scale, rep.channel_stats[0].smoothquant_scale)
        self.assertIn(1, rep.flagged_channels)

    def test_fp8_quantization_higher_sqnr_than_int4_on_outlier(self) -> None:
        weights = [[10.0], [-0.05], [0.04], [-0.03], [0.02], [-0.01], [0.02], [-0.02]]
        r_int4 = scan_quantization_outliers(weights, config=ScanConfig(group_size=8), quant_format="int4")
        r_fp8 = scan_quantization_outliers(weights, config=ScanConfig(group_size=8), quant_format="fp8")
        self.assertGreater(r_fp8.mean_sqnr_db, r_int4.mean_sqnr_db)

    def test_group_int_quantize_preserves_zeros(self) -> None:
        self.assertEqual(quantize_dequantize_group_int([0.0, 0.0, 0.0, 0.0], bits=4, group_size=2), [0.0, 0.0, 0.0, 0.0])

    def test_invalid_matrices_raise_error(self) -> None:
        with self.assertRaises(OutlierScanError):
            scan_quantization_outliers([])
        with self.assertRaises(OutlierScanError):
            scan_quantization_outliers([[1.0, 2.0], [1.0]])
        with self.assertRaises(OutlierScanError):
            scan_quantization_outliers([[1.0, 2.0]], activations=[[1.0]])

    def test_cli_demo_and_input(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(main(["--demo", "--json"]), 0)
        out = json.loads(buf.getvalue())
        self.assertIn(3, out["flagged_channels"])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "weights.json"
            p.write_text(
                json.dumps({"weights": [[0.2, -0.2], [-0.2, 0.2], [0.2, -0.2], [-0.2, 0.2]]}),
                encoding="utf-8",
            )
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                self.assertEqual(main(["--input", str(p), "--json"]), 0)
            self.assertEqual(json.loads(buf2.getvalue())["flagged_channels"], [])


if __name__ == "__main__":
    unittest.main()
