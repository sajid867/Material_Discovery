"""
Material Discovery - Baseline Experiment
Dataset : matbench_mp_e_form (subset)
Task    : Predict formation energy (eV/atom)
Model   : Random Forest on simple atomic features
Metric  : MAE
"""

import json, gzip, io, requests, random
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from pymatgen.core import Structure

DATASET_URL = "https://ml.materialsproject.org/projects/matbench_mp_e_form.json.gz"

def load_dataset(max_samples=1000):
    print("Downloading dataset...")
    r = requests.get(DATASET_URL, timeout=120)
    with gzip.open(io.BytesIO(r.content)) as f:
        raw = json.load(f)
    entries = raw["data"]
    random.seed(42)
    random.shuffle(entries)
    return entries[:max_samples]

def featurize(struct_dict):
    """Extract simple features: avg atomic number, avg electronegativity, density, num sites."""
    s = Structure.from_dict(struct_dict)
    atomic_nums = [site.specie.Z for site in s]
    electros    = [site.specie.X for site in s if site.specie.X]
    return [
        np.mean(atomic_nums),
        np.std(atomic_nums),
        np.mean(electros),
        np.std(electros),
        s.density,
        len(s),
    ]

def main():
    entries = load_dataset(1000)

    print("Extracting features...")
    X, y = [], []
    for struct_dict, e_form in entries:
        try:
            X.append(featurize(struct_dict))
            y.append(e_form)
        except Exception:
            pass

    X, y = np.array(X), np.array(y)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print(f"Train: {len(X_train)}  |  Test: {len(X_test)}")

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest":     RandomForestRegressor(n_estimators=100, random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        results[name] = (mae, preds)
        print(f"{name:20s} -> MAE: {mae:.4f} eV/atom")

    # Plot: predicted vs actual for both models
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (name, (mae, preds)) in zip(axes, results.items()):
        ax.scatter(y_test, preds, alpha=0.4, s=10)
        lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
        ax.plot(lims, lims, "r--", linewidth=1)
        ax.set_xlabel("Actual (eV/atom)")
        ax.set_ylabel("Predicted (eV/atom)")
        ax.set_title(f"{name}\nMAE = {mae:.4f} eV/atom")

    plt.tight_layout()
    plt.savefig("results.png", dpi=150)
    print("\nPlot saved: results.png")
    print("Done!")

if __name__ == "__main__":
    main()
