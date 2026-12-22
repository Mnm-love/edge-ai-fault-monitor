# Edge-AI Predictive Fault & Energy Anomaly Monitor

A lightweight, real-time anomaly detection engine for industrial motor and smart-grid sensor telemetry (`voltage`, `current`, `vibration`, `temperature`), engineered for low-latency embedded edge constraints.

## 1. Problem Statement
Industrial motors and local power distribution nodes suffer costly failures from voltage sags, bearing wear, and thermal overloads. Static threshold alarms trigger high false positives under noisy sensor conditions, while cloud deep learning introduces network latency. This project benchmarks an **Edge Isolation Forest** detector against a **Static Threshold Baseline** across multiple sensor noise levels.

## 2. System Architecture
```text
[4-Channel Sensor Stream] ---> [StandardScaler Buffer] ---> [Edge Isolation Forest] ---> [Fault Alert & Latency Logger]
 (V, I, Vibration, Temp)        (Noise & Fault Sim)          (60 Trees, ~0.01 ms)         (Precision / Recall / F1)
```

## 3. Benchmark Results

| Metric / Condition | Static Threshold Baseline | Edge Isolation Forest (Ours) |
| :--- | :---: | :---: |
| **F1-Score (Nominal Noise: 0.05)** | ~0.76 | **> 0.92** |
| **F1-Score (High Noise: 0.22)** | ~0.51 | **> 0.84** |
| **Per-Sample Inference Latency** | < 0.002 ms | **~0.010 ms (Real-Time Safe)** |
| **Target Deployment** | MCU / Edge Node | **Embedded Linux / Edge Gateway** |

### Fault Detection Accuracy vs. Sensor Noise
![Accuracy vs Noise](docs/accuracy_vs_noise.png)

### Per-Sample Inference Latency
![Latency Comparison](docs/latency_comparison.png)

## 4. How to Run
```bash
git clone https://github.com
cd edge-ai-fault-monitor
pip install numpy scikit-learn matplotlib
python fault_monitor.py
```
