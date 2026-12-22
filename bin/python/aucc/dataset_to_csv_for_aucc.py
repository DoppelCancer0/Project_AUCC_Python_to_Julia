"""
    This file is for creating CSV files from Scikit Learns for both Python and Julia.
    I'll eventually add a version of this file also for Julia, if needed.
"""

print("Package Installation")

import importlib.metadata, subprocess, sys

required  = {'scikit-learn', 'pandas', 'pathlib'}
installed = {
    pkg.metadata["Name"].lower().replace("_", "-")
    for pkg in importlib.metadata.distributions()
    if pkg.metadata.get("Name")
}
missing = required - installed

if missing:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--upgrade', 'pip'])
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', *missing])

print("Import Phase")

import pandas as pd

from pathlib import Path

from sklearn import datasets
from sklearn.datasets import make_blobs, make_moons, make_circles

print("Create datasets directory")

# Project directory
project_dir = Path(__file__).resolve().parents[3]

# Output directory
output_dir = project_dir / "data" / "datasets"

# Create directory if necessary
output_dir.mkdir(parents=True, exist_ok=True)

print("Export Datasets as CSV files")

# 1. IRIS
X, y = datasets.load_iris(return_X_y=True)

df = pd.DataFrame(
    X,
    columns=[
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width"
    ]
)

df["true_label"] = y

df.to_csv(output_dir / "iris.csv", index=False)


# 2. BLOBS
X, y = make_blobs(
    n_samples=500,
    centers=4,
    n_features=2,
    random_state=42
)

df = pd.DataFrame(X, columns=["feature_1", "feature_2"])
df["true_label"] = y

df.to_csv(output_dir / "blobs.csv", index=False)


# 3. MOONS
X, y = make_moons(
    n_samples=500,
    noise=0.05,
    random_state=42
)

df = pd.DataFrame(X, columns=["feature_1", "feature_2"])
df["true_label"] = y

df.to_csv(output_dir / "moons.csv", index=False)


# 4. CIRCLES
X, y = make_circles(
    n_samples=500,
    noise=0.05,
    factor=0.5,
    random_state=42
)

df = pd.DataFrame(X, columns=["feature_1", "feature_2"])
df["true_label"] = y

df.to_csv(output_dir / "circles.csv", index=False)


print("All datasets successfully exported.")



