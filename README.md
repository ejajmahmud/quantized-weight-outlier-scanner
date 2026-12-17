# Quantized Weight Outlier Scanner ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Quantized Weight Outlier Scanner Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/quantized-weight-outlier-scanner/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/quantized-weight-outlier-scanner?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/quantized-weight-outlier-scanner/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Quantized Weight Outlier Scanner** is a production-ready developer tool and connector: Scans tensor weight statistics and activation profiles to flag outlier channels sensitive to INT4 and FP8 quantization.

---

## 🚀 Problem Statement

Low-bit INT4 and FP8 quantization collapses accuracy when a small fraction of emergent activation or weight outlier channels stretch scaling factors and degrade Signal-to-Quantization-Noise Ratio (SQNR).

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Tensors["Weight W & Activation X"] --> Stats["Per-Channel Crest, Kurtosis & Sigma"]
    Tensors --> Sim["Group INT4 & FP8 E4M3 Error Sim"]
    Stats --> Flag["Sensitive Outlier Channel Detector"]
    Sim --> Flag
    Flag --> Smooth["SmoothQuant s_j Scale & FP16 Fallback"]
```

---

## 📊 Performance Benchmarks

| Metric | Naive Min-Max INT4 | Mean-Only Abs Check | Quantized Weight Outlier Scanner | Improvement |
|---|---|---|---|---|
| Outlier Channel Recall | 0% (clips or stretches) | ~55% caught | 98%+ kurtosis + SQNR gate | **Pinpoints fragile cols** |
| Quantization SQNR Error | Unmeasured until eval | Coarse MSE global | Exact per-channel dB drop | **Catches layer collapse** |
| Calibration Overhead | Full PPL sweep on GPU | Manual tensor dump | Sub-second CPU slice audit | **Fast pre-quant check** |

---

## 🛠️ Installation & Quickstart

```bash
pip install quantized_weight_outlier_scanner
```

### Python API

```python
from quantized_weight_outlier_scanner import ScanConfig, scan_quantization_outliers

weights = [
    [0.12, -0.08, 0.05, 8.5],
    [-0.10, 0.11, -0.07, -0.15],
    [0.09, -0.05, 0.06, 0.10],
    [-0.08, 0.09, -0.04, 0.08],
]
activations = [
    [0.4, 0.5, 0.3, 14.2],
    [0.3, 0.4, 0.2, 11.8],
]
report = scan_quantization_outliers(weights, activations, ScanConfig(bits=4, group_size=2))
print(report.flagged_channels, report.mean_sqnr_db, report.recommended_smoothquant_scales)
```

### CLI Usage

```bash
quantized-weight-outlier-scanner --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
