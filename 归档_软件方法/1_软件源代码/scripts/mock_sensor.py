#!/usr/bin/env python3
"""
Mock sensor script for testing the observation data API.

Simulates a wind tunnel pressure sensor by:
1. Loading CFD results as "truth"
2. Subsampling to simulate sparse sensors
3. Adding Gaussian noise to simulate measurement error
4. Pushing data to the API via REST or WebSocket

Usage:
    # REST mode: single upload
    python scripts/mock_sensor.py --airfoil naca4412 --mode rest

    # REST mode: upload multiple airfoils
    python scripts/mock_sensor.py --airfoil naca4412,rae2822 --mode rest

    # WebSocket mode: stream data every 2 seconds
    python scripts/mock_sensor.py --airfoil naca4412 --mode ws --interval 2

    # Custom sensor config
    python scripts/mock_sensor.py --airfoil naca4412 --n-sensors 15 --noise-std 0.08
"""

import argparse
import json
import sys
import time
import numpy as np
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

CFD_DIR = REPO_ROOT / "results" / "cfd"


def load_cfd_truth(airfoil: str, condition: str = None):
    """Load CFD Cp data as ground truth."""
    airfoil_dir = CFD_DIR / airfoil
    if not airfoil_dir.exists():
        print(f"Error: No CFD data for {airfoil}")
        return None, None, None

    # Find a condition
    if condition:
        cp_path = airfoil_dir / condition / "cp_data.csv"
    else:
        # Use first available condition
        conditions = [d for d in airfoil_dir.iterdir() if d.is_dir() and (d / "cp_data.csv").exists()]
        if not conditions:
            print(f"Error: No cp_data.csv found for {airfoil}")
            return None, None, None
        cond_dir = conditions[0]
        condition = cond_dir.name
        cp_path = cond_dir / "cp_data.csv"

    # Parse condition
    aoa_deg = 0.0
    if "aoa" in condition:
        try:
            aoa_str = condition.split("aoa")[1].split("_")[0]
            aoa_deg = float(aoa_str)
        except (ValueError, IndexError):
            pass

    # Load CSV
    data = np.loadtxt(cp_path, delimiter=",", skiprows=1)
    x = data[:, 0]
    cp = data[:, 1] if data.shape[1] > 1 else data[:, 1]

    return x, cp, aoa_deg


def simulate_sensors(x_truth, cp_truth, n_sensors=10, noise_std=0.05, seed=42):
    """
    Simulate sparse sensor measurements from CFD truth.

    Args:
        x_truth: true x/c coordinates
        cp_truth: true Cp values
        n_sensors: number of simulated sensors
        noise_std: Gaussian noise standard deviation
        seed: random seed

    Returns:
        x_sensor, cp_sensor, cp_error
    """
    rng = np.random.RandomState(seed)

    # Select sensor locations (mix of leading edge dense + uniform)
    n_le = max(1, n_sensors // 3)  # 1/3 near leading edge
    n_rest = n_sensors - n_le

    x_le = rng.uniform(0.01, 0.15, n_le)
    x_rest = rng.uniform(0.15, 0.95, n_rest)
    x_sensors = np.sort(np.concatenate([x_le, x_rest]))

    # Interpolate truth at sensor locations
    cp_true = np.interp(x_sensors, x_truth, cp_truth)

    # Add noise
    noise = rng.normal(0, noise_std, len(x_sensors))
    cp_measured = cp_true + noise
    cp_error = np.full_like(x_sensors, noise_std)

    return x_sensors, cp_measured, cp_error


def push_rest(host, port, airfoil, aoa_deg, x, cp, cp_error, source="mock_sensor"):
    """Push observation data via REST API."""
    import requests

    url = f"http://{host}:{port}/api/observations"
    payload = {
        "airfoil": airfoil,
        "aoa_deg": aoa_deg,
        "source": source,
        "x": x.tolist(),
        "cp": cp.tolist(),
        "cp_error": cp_error.tolist(),
        "metadata": {
            "type": "mock_sensor",
            "noise_std": float(cp_error[0]),
            "n_sensors": len(x),
        },
    }

    try:
        resp = requests.post(url, json=payload, timeout=10, proxies={"http": None, "https": None})
        if resp.status_code == 200:
            data = resp.json()
            print(f"  [OK] Uploaded: obs_id={data['obs_id']}, "
                  f"n={data['n_points']}, Cp=[{data['cp_min']:.3f}, {data['cp_max']:.3f}]")
            return data
        else:
            print(f"  [ERROR] {resp.status_code}: {resp.text}")
            return None
    except requests.ConnectionError:
        print(f"  [ERROR] Cannot connect to {url}")
        return None


def push_ws(host, port, airfoil, aoa_deg, x, cp, cp_error, interval=2.0, count=5):
    """Push observation data via WebSocket with streaming."""
    try:
        import websocket
    except ImportError:
        print("Error: websocket-client not installed. Run: pip install websocket-client")
        return

    url = f"ws://{host}:{port}/ws/observations"
    print(f"Connecting to {url}...")

    ws = websocket.create_connection(url, timeout=10)
    print(f"Connected! Streaming {count} observations every {interval}s...")

    rng = np.random.RandomState()
    for i in range(count):
        # Add new random noise each time (simulating real sensor variation)
        noise = rng.normal(0, float(cp_error[0]), len(x))
        cp_noisy = cp + noise

        payload = json.dumps({
            "airfoil": airfoil,
            "aoa_deg": aoa_deg,
            "source": "mock_sensor_ws",
            "x": x.tolist(),
            "cp": cp_noisy.tolist(),
            "cp_error": cp_error.tolist(),
        })

        ws.send(payload)
        resp = ws.recv()
        data = json.loads(resp)

        if "error" in data:
            print(f"  [{i+1}/{count}] ERROR: {data['error']}")
        else:
            print(f"  [{i+1}/{count}] Received: obs_id={data['obs_id']}, "
                  f"Cp=[{data['cp_min']:.3f}, {data['cp_max']:.3f}]")

        if i < count - 1:
            time.sleep(interval)

    ws.close()
    print("WebSocket closed.")


def main():
    parser = argparse.ArgumentParser(description="Mock sensor data generator")
    parser.add_argument("--airfoil", type=str, default="naca4412",
                        help="Airfoil name(s), comma-separated")
    parser.add_argument("--condition", type=str, default=None,
                        help="Condition ID (e.g., aoa4.0_re3.0e6_ma0.5)")
    parser.add_argument("--mode", choices=["rest", "ws"], default="rest",
                        help="Push mode: rest or ws (websocket)")
    parser.add_argument("--n-sensors", type=int, default=10,
                        help="Number of simulated sensors")
    parser.add_argument("--noise-std", type=float, default=0.05,
                        help="Measurement noise std")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    # WebSocket specific
    parser.add_argument("--interval", type=float, default=2.0,
                        help="Streaming interval in seconds (ws mode)")
    parser.add_argument("--count", type=int, default=5,
                        help="Number of observations to stream (ws mode)")

    args = parser.parse_args()
    airfoils = [a.strip() for a in args.airfoil.split(",")]

    print("=" * 60)
    print("Mock Sensor Data Generator")
    print("=" * 60)
    print(f"Airfoils: {airfoils}")
    print(f"Mode: {args.mode}")
    print(f"Sensors: {args.n_sensors}, Noise: {args.noise_std}")
    print(f"Server: {args.host}:{args.port}")
    print("=" * 60)

    for airfoil in airfoils:
        print(f"\n--- {airfoil} ---")

        # Load CFD truth
        x_truth, cp_truth, aoa_deg = load_cfd_truth(airfoil, args.condition)
        if x_truth is None:
            continue

        print(f"  CFD truth: {len(x_truth)} points, AoA={aoa_deg}°, "
              f"Cp=[{cp_truth.min():.3f}, {cp_truth.max():.3f}]")

        # Simulate sensors
        x_sensor, cp_sensor, cp_error = simulate_sensors(
            x_truth, cp_truth,
            n_sensors=args.n_sensors,
            noise_std=args.noise_std,
            seed=args.seed,
        )
        print(f"  Sensors: {len(x_sensor)} points, "
              f"Cp=[{cp_sensor.min():.3f}, {cp_sensor.max():.3f}]")

        # Push data
        if args.mode == "rest":
            push_rest(args.host, args.port, airfoil, aoa_deg,
                      x_sensor, cp_sensor, cp_error)
        else:
            push_ws(args.host, args.port, airfoil, aoa_deg,
                    x_sensor, cp_sensor, cp_error,
                    interval=args.interval, count=args.count)

    print("\nDone!")


if __name__ == "__main__":
    main()
