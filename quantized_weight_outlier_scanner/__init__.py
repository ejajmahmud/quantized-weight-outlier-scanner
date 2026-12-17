"""Quantized Weight Outlier Scanner: INT4/FP8 sensitivity and SmoothQuant channel profiler."""
from .core import (
    ChannelOutlierStats,
    OutlierScanError,
    QuantizationScanReport,
    ScanConfig,
    quantize_dequantize_group_int,
    scan_quantization_outliers,
)

__version__ = "0.1.0"
__all__ = [
    "ChannelOutlierStats",
    "OutlierScanError",
    "QuantizationScanReport",
    "ScanConfig",
    "quantize_dequantize_group_int",
    "scan_quantization_outliers",
]
