"""Reproduce the short Coursera course 1 frequency tables and graphs.

Uses the Microsoft-hosted teaching CSV already downloaded for the capstone.
Run: python course1_analysis.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE_URL = "https://synapseaisolutionsa.z13.web.core.windows.net/data/bankcustomerchurn/churn.csv"
SOURCE = HERE / "churn.csv"
EXPECTED_SHA256 = "3996cd1fa372e0db0cd9c0ebac35bbd4e8e3c65fb942bb010c826e7b1eeef0a0"
if not SOURCE.exists():
    with urlopen(SOURCE_URL, timeout=60) as response:
        SOURCE.write_bytes(response.read())
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == EXPECTED_SHA256
df = pd.read_csv(SOURCE)
assert len(df) == 10_000

# Explicitly preserve unknown values instead of silently recoding them.
age = pd.to_numeric(df["Age"], errors="coerce")
products = pd.to_numeric(df["NumOfProducts"], errors="coerce")
active = pd.to_numeric(df["IsActiveMember"], errors="coerce")
exited = pd.to_numeric(df["Exited"], errors="coerce")

managed = pd.DataFrame(index=df.index)
managed["Age group"] = pd.cut(
    age, bins=[17, 29, 39, 49, 59, 120],
    labels=["18–29", "30–39", "40–49", "50–59", "60+"],
)
managed["Activity"] = pd.Categorical(active.map({0: "Inactive", 1: "Active"}),
                                     categories=["Inactive", "Active"])
managed["Product group"] = pd.Categorical(
    products.map({1: "One", 2: "Two", 3: "Three or four", 4: "Three or four"}),
    categories=["One", "Two", "Three or four"])
managed["Exit status"] = pd.Categorical(exited.map({0: "Retained", 1: "Exited"}),
                                        categories=["Retained", "Exited"])

tables = {}
for column in managed:
    counts = managed[column].value_counts(dropna=False, sort=False)
    tables[column] = {
        str(label): {"n": int(n), "pct": round(100 * int(n) / len(managed), 2)}
        for label, n in counts.items()
    }
    print(f"\n{column} (N={len(managed)})")
    print(pd.DataFrame.from_dict(tables[column], orient="index"))

age_exit = pd.crosstab(managed["Age group"], managed["Exit status"], dropna=False)
age_exit["Exit rate (%)"] = 100 * age_exit["Exited"] / age_exit[["Exited", "Retained"]].sum(axis=1)
print("\nAge group by exit status")
print(age_exit.round(2))

out = HERE / "figures"
out.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})

for column, filename, color in [
    ("Age group", "age_groups.png", "#177a82"),
    ("Activity", "activity.png", "#426da9"),
    ("Product group", "product_groups.png", "#8a5a9e"),
    ("Exit status", "exit_status.png", "#b46346"),
]:
    counts = managed[column].value_counts(sort=False)
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    bars = ax.bar([str(x) for x in counts.index], counts.to_numpy(), color=color)
    ax.set(xlabel=column, ylabel="Customers", title=f"Distribution of {column.lower()} (N=10,000)")
    ax.bar_label(bars, padding=3, labels=[f"{n:,}" for n in counts])
    ax.set_ylim(0, max(counts) * 1.15)
    fig.tight_layout()
    fig.savefig(out / filename, dpi=180)
    plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 3.5))
bars = ax.bar([str(x) for x in age_exit.index], age_exit["Exit rate (%)"], color="#177a82")
ax.set(xlabel="Age group (years)", ylabel="Exited (%)",
       title="Observed exit rate by age group", ylim=(0, 65))
ax.bar_label(bars, padding=3, labels=[f"{x:.1f}%" for x in age_exit["Exit rate (%)"]])
fig.tight_layout()
fig.savefig(out / "age_exit_rate.png", dpi=180)
plt.close(fig)

(HERE / "results.json").write_text(json.dumps({
    "frequencies": tables,
    "age_by_exit": age_exit.round(4).to_dict(orient="index"),
}, indent=2), encoding="utf-8")
