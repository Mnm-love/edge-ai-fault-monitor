import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score

np.random.seed(42)

def generate_telemetry(n_samples=2500, anomaly_ratio=0.08, noise_std=0.05):
    t = np.linspace(0, 50 * np.pi, n_samples)
    # Coupled nominal motor/grid signals
    load = np.sin(t)
    voltage = 220.0 + 3.0 * load + np.random.normal(0, noise_std * 16, n_samples)
    current = 15.0 + 2.2 * load + np.random.normal(0, noise_std * 3.5, n_samples)
    vibration = 1.8 + 0.45 * load + np.random.normal(0, noise_std * 0.9, n_samples)
    temp = 60.0 + 2.5 * np.sin(0.5 * t) + np.random.normal(0, noise_std * 3.0, n_samples)

    labels = np.zeros(n_samples, dtype=int)
    n_anomalies = int(n_samples * anomaly_ratio)
    fault_indices = np.random.choice(np.arange(600, n_samples), size=n_anomalies, replace=False)

    for idx in fault_indices:
        labels[idx] = 1
        fault_type = idx % 3
        if fault_type == 0:    # Winding impedance shift (high current at low load/voltage)
            voltage[idx] -= np.random.uniform(9, 14)
            current[idx] += np.random.uniform(3.8, 5.2)
        elif fault_type == 1:  # Early bearing degradation (vibration out of phase with load)
            vibration[idx] += np.random.uniform(1.1, 1.6)
            temp[idx] += np.random.uniform(5.5, 8.5)
        else:                  # Power factor / thermal coupling anomaly
            current[idx] += np.random.uniform(3.2, 4.5)
            vibration[idx] += np.random.uniform(0.9, 1.3)
            temp[idx] += np.random.uniform(5.0, 7.5)

    X = np.column_stack([voltage, current, vibration, temp])
    return X, labels

def threshold_detector(X):
    # Static single-channel bounds fail on subtle coupled faults and trigger on noise spikes
    v_fault = (X[:, 0] < 211.0) | (X[:, 0] > 229.0)
    c_fault = X[:, 1] > 18.8
    vib_fault = X[:, 2] > 2.65
    t_fault = X[:, 3] > 65.5
    return (v_fault | c_fault | vib_fault | t_fault).astype(int)

def benchmark_models():
    noise_levels = [0.02, 0.05, 0.10, 0.15, 0.22, 0.30]
    iforest_f1, thresh_f1 = [], []
    iforest_latencies, thresh_latencies = [], []

    print("=" * 68)
    print(" EDGE-AI INDUSTRIAL MOTOR & GRID TELEMETRY BENCHMARK")
    print("=" * 68)

    for noise in noise_levels:
        X, y = generate_telemetry(n_samples=2500, anomaly_ratio=0.08, noise_std=noise)
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[:600])
        X_test_scaled = scaler.transform(X[600:])
        X_test_raw, y_test = X[600:], y[600:]

        clf = IsolationForest(n_estimators=60, contamination=0.015, random_state=42)
        clf.fit(X_train)

        t0 = time.perf_counter()
        raw_preds = clf.predict(X_test_scaled)
        t1 = time.perf_counter()
        y_pred_if = np.where(raw_preds == -1, 1, 0)
        lat_if_ms = ((t1 - t0) / len(X_test_scaled)) * 1000.0

        t2 = time.perf_counter()
        y_pred_th = threshold_detector(X_test_raw)
        t3 = time.perf_counter()
        lat_th_ms = ((t3 - t2) / len(X_test_raw)) * 1000.0

        f1_if = f1_score(y_test, y_pred_if)
        f1_th = f1_score(y_test, y_pred_th)

        iforest_f1.append(f1_if)
        thresh_f1.append(f1_th)
        iforest_latencies.append(lat_if_ms)
        thresh_latencies.append(lat_th_ms)

        if noise == 0.05:
            prec = precision_score(y_test, y_pred_if)
            rec = recall_score(y_test, y_pred_if)
            print(f"[Nominal Noise = {noise:.2f}] Isolation Forest -> Precision: {prec:.3f} | Recall: {rec:.3f} | F1: {f1_if:.3f} | Latency: {lat_if_ms:.4f} ms/sample")

    plt.figure(figsize=(7.5, 4.5))
    plt.plot(noise_levels, iforest_f1, marker="o", linewidth=2.2, color="#1d4ed8", label="Edge Isolation Forest (Multi-Sensor)")
    plt.plot(noise_levels, thresh_f1, marker="s", linestyle="--", linewidth=2, color="#dc2626", label="Static Threshold Baseline")
    plt.title("Fault Detection F1-Score Across Sensor Noise Levels", fontsize=12, fontweight="bold")
    plt.xlabel("Sensor Gaussian Noise Level (std factor)", fontsize=10)
    plt.ylabel("F1-Score (Higher is Better)", fontsize=10)
    plt.ylim(0.2, 1.02)
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig("docs/accuracy_vs_noise.png", dpi=200)
    plt.close()

    models = ["Static Threshold\n(Rule-Based)", "Edge Isolation Forest\n(60 Trees)"]
    avg_latencies = [np.mean(thresh_latencies), np.mean(iforest_latencies)]

    plt.figure(figsize=(6.8, 4.3))
    bars = plt.bar(models, avg_latencies, color=["#64748b", "#059669"], width=0.45)
    plt.title("Per-Sample Inference Latency (Real-Time Edge Constraint)", fontsize=12, fontweight="bold")
    plt.ylabel("Latency per Telemetry Frame (ms)", fontsize=10)
    plt.grid(axis="y", linestyle=":", alpha=0.7)
    for bar, val in zip(bars, avg_latencies):
        plt.text(bar.get_x() + bar.get_width()/2, val + (max(avg_latencies)*0.03), f"{val:.4f} ms", ha="center", fontweight="bold", fontsize=9.5)
    plt.tight_layout()
    plt.savefig("docs/latency_comparison.png", dpi=200)
    plt.close()

    print("\nUpdated charts saved to docs/accuracy_vs_noise.png and docs/latency_comparison.png")

if __name__ == "__main__":
    benchmark_models()
