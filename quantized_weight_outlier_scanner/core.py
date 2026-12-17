"""Scans weight and activation tensors for outlier channels sensitive to INT4/FP8 quantization."""
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


FP8_E4M3_MAX = 448.0


class OutlierScanError(ValueError):
    """Raised when tensor shapes or quantization scan parameters are invalid."""


@dataclass(frozen=True)
class ScanConfig:
    """Configuration for INT4/FP8 outlier sensitivity scanning."""

    bits: int = 4
    group_size: int = 32
    crest_threshold: float = 3.5
    kurtosis_threshold: float = 4.0
    sqnr_alert_db: float = 16.0
    smoothquant_alpha: float = 0.5


@dataclass(frozen=True)
class ChannelOutlierStats:
    """Numerical profile and simulated quantization error for a single column/channel."""

    channel_index: int
    weight_max_abs: float
    weight_rms: float
    crest_factor: float
    excess_kurtosis: float
    activation_max_abs: float
    sim_sqnr_db: float
    sim_rmse: float
    smoothquant_scale: float
    is_flagged: bool
    flag_reasons: Tuple[str, ...]


@dataclass(frozen=True)
class QuantizationScanReport:
    """Aggregate outlier sensitivity report across all channels of a tensor."""

    rows: int
    channels: int
    quant_format: str
    mean_sqnr_db: float
    min_sqnr_db: float
    flagged_channels: Tuple[int, ...]
    recommended_fp16_fallback: Tuple[int, ...]
    recommended_smoothquant_scales: Tuple[float, ...]
    channel_stats: Tuple[ChannelOutlierStats, ...]


def _validate_matrix(mat: Sequence[Sequence[float]], name: str) -> Tuple[int, int]:
    if not mat:
        raise OutlierScanError(f"{name} must be non-empty.")
    cols = len(mat[0])
    if cols <= 0:
        raise OutlierScanError(f"{name} must have at least one column.")
    for r in mat:
        if len(r) != cols:
            raise OutlierScanError(f"Ragged row width in {name}: expected {cols}, got {len(r)}.")
        for v in r:
            if math.isnan(v) or math.isinf(v):
                raise OutlierScanError(f"Non-finite value in {name}: {v}")
    return len(mat), cols


def quantize_dequantize_group_int(values: Sequence[float], bits: int = 4, group_size: int = 32) -> List[float]:
    """Simulate symmetric group-wise integer quantization (INT4/INT8) and dequantization."""
    if bits not in (4, 8):
        raise OutlierScanError("bits must be 4 or 8 for integer simulation.")
    if group_size <= 0:
        raise OutlierScanError("group_size must be positive.")
    qmax = (1 << (bits - 1)) - 1
    out: List[float] = []
    for start in range(0, len(values), group_size):
        grp = values[start : start + group_size]
        amax = max(abs(x) for x in grp)
        if amax == 0.0:
            out.extend([0.0] * len(grp))
            continue
        scale = amax / qmax
        for x in grp:
            q = max(-qmax, min(qmax, round(x / scale)))
            out.append(q * scale)
    return out


def _quantize_dequantize_fp8_e4m3(values: Sequence[float]) -> List[float]:
    """Simulate per-channel scaled FP8 E4M3 quantization (3 mantissa bits, max=448)."""
    amax = max(abs(x) for x in values) if values else 0.0
    if amax == 0.0:
        return [0.0] * len(values)
    scale = amax / FP8_E4M3_MAX
    out: List[float] = []
    for x in values:
        scaled = max(-FP8_E4M3_MAX, min(FP8_E4M3_MAX, x / scale))
        if scaled == 0.0:
            out.append(0.0)
            continue
        sign = -1.0 if scaled < 0 else 1.0
        mag = abs(scaled)
        exp = math.floor(math.log2(mag)) if mag > 0 else 0
        step = 2.0 ** (exp - 3)
        q_mag = round(mag / step) * step
        out.append(sign * q_mag * scale)
    return out


def _channel_metrics(col: Sequence[float]) -> Tuple[float, float, float, float]:
    n = len(col)
    amax = max(abs(x) for x in col)
    mean = sum(col) / n
    sq_mean = sum(x * x for x in col) / n
    rms = math.sqrt(sq_mean)
    crest = (amax / rms) if rms > 0.0 else 1.0
    var = sum((x - mean) ** 2 for x in col) / n
    if var <= 1e-18:
        kurt = 0.0
    else:
        m4 = sum((x - mean) ** 4 for x in col) / n
        kurt = (m4 / (var * var)) - 3.0
    return amax, rms, crest, kurt


def _sqnr_and_rmse(orig: Sequence[float], quant: Sequence[float]) -> Tuple[float, float]:
    sig_pow = sum(x * x for x in orig)
    err_pow = sum((a - b) ** 2 for a, b in zip(orig, quant))
    rmse = math.sqrt(err_pow / len(orig))
    if err_pow <= 1e-18:
        return 60.0, 0.0
    if sig_pow <= 1e-18:
        return 0.0, rmse
    sqnr = 10.0 * math.log10(sig_pow / err_pow)
    return sqnr, rmse


def scan_quantization_outliers(
    weights: Sequence[Sequence[float]],
    activations: Optional[Sequence[Sequence[float]]] = None,
    config: Optional[ScanConfig] = None,
    quant_format: str = "int4",
) -> QuantizationScanReport:
    """Profile weight/activation channels and flag INT4/FP8 quantization outlier hotspots."""
    cfg = config or ScanConfig()
    rows, cols = _validate_matrix(weights, "weights")
    if quant_format not in ("int4", "int8", "fp8"):
        raise OutlierScanError("quant_format must be 'int4', 'int8', or 'fp8'.")
    if not (0.0 <= cfg.smoothquant_alpha <= 1.0):
        raise OutlierScanError("smoothquant_alpha must be in [0, 1].")

    act_col_max: List[float] = [1.0] * cols
    if activations is not None:
        _, act_cols = _validate_matrix(activations, "activations")
        if act_cols != cols:
            raise OutlierScanError(f"Activation channel count {act_cols} != weight channels {cols}.")
        for c in range(cols):
            act_col_max[c] = max(abs(activations[r][c]) for r in range(len(activations)))

    stats: List[ChannelOutlierStats] = []
    flagged: List[int] = []
    fp16_fallback: List[int] = []
    scales: List[float] = []

    act_baseline = sorted(act_col_max)[(cols - 1) // 2]
    for c in range(cols):
        col = [weights[r][c] for r in range(rows)]
        w_max, w_rms, crest, kurt = _channel_metrics(col)
        if quant_format == "fp8":
            q_col = _quantize_dequantize_fp8_e4m3(col)
        else:
            bits = 4 if quant_format == "int4" else 8
            q_col = quantize_dequantize_group_int(col, bits=bits, group_size=cfg.group_size)
        sqnr, rmse = _sqnr_and_rmse(col, q_col)

        a_max = act_col_max[c]
        w_safe = max(w_max, 1e-6)
        a_safe = max(a_max, 1e-6)
        sq_scale = (a_safe ** cfg.smoothquant_alpha) / (w_safe ** (1.0 - cfg.smoothquant_alpha))

        reasons: List[str] = []
        if crest >= cfg.crest_threshold:
            reasons.append("high_crest_factor")
        if kurt >= cfg.kurtosis_threshold:
            reasons.append("heavy_tail_kurtosis")
        if sqnr < cfg.sqnr_alert_db and w_rms > 1e-6:
            reasons.append("low_sqnr")
        if activations is not None and a_max >= 5.0 * max(1e-6, act_baseline):
            reasons.append("activation_outlier")

        is_flag = len(reasons) > 0
        if is_flag:
            flagged.append(c)
        if len(reasons) >= 2 or (sqnr < cfg.sqnr_alert_db and w_rms > 1e-6):
            fp16_fallback.append(c)
        scales.append(round(sq_scale, 4))

        stats.append(
            ChannelOutlierStats(
                channel_index=c,
                weight_max_abs=round(w_max, 6),
                weight_rms=round(w_rms, 6),
                crest_factor=round(crest, 4),
                excess_kurtosis=round(kurt, 4),
                activation_max_abs=round(a_max, 6),
                sim_sqnr_db=round(sqnr, 3),
                sim_rmse=round(rmse, 6),
                smoothquant_scale=round(sq_scale, 4),
                is_flagged=is_flag,
                flag_reasons=tuple(reasons),
            )
        )

    sqnrs = [s.sim_sqnr_db for s in stats]
    return QuantizationScanReport(
        rows=rows,
        channels=cols,
        quant_format=quant_format,
        mean_sqnr_db=round(sum(sqnrs) / len(sqnrs), 3),
        min_sqnr_db=round(min(sqnrs), 3),
        flagged_channels=tuple(flagged),
        recommended_fp16_fallback=tuple(fp16_fallback),
        recommended_smoothquant_scales=tuple(scales),
        channel_stats=tuple(stats),
    )
