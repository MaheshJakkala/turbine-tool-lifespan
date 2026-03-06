"""
utils.py
--------
EDA and visualisation helpers for the Turbine Tool Lifespan project.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


CATEGORICAL_COLS = ["partType", "microstructure", "seedLocation", "castType"]


def plot_categorical_distributions(df: pd.DataFrame, save_dir: str = None):
    """
    Count plots for all four categorical manufacturing descriptor columns.
    These show the balance/imbalance of component types in the dataset.
    """
    for col in CATEGORICAL_COLS:
        plt.figure(figsize=(10, 6))
        sns.countplot(x=col, data=df)
        plt.title(f"Distribution of {col}")
        plt.xlabel(col)
        plt.ylabel("Count")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        if save_dir:
            plt.savefig(f"{save_dir}/{col.lower()}_distribution.png", dpi=150)
        plt.show()


def plot_lifespan_distribution(df: pd.DataFrame, threshold: int = 1500, save_dir: str = None):
    """Histogram of Lifespan with threshold line marked."""
    plt.figure(figsize=(10, 6))
    plt.hist(df["Lifespan"], bins=40, color="steelblue", edgecolor="white", alpha=0.8)
    plt.axvline(x=threshold, color="red", linestyle="--", linewidth=2,
                label=f"Threshold ({threshold} hrs)")
    plt.title("Lifespan Distribution with Classification Threshold")
    plt.xlabel("Lifespan (operating hours)")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    if save_dir:
        plt.savefig(f"{save_dir}/lifespan_distribution.png", dpi=150)
    plt.show()


def plot_regression_comparison(results_df: pd.DataFrame, save_dir: str = None):
    """
    Side-by-side bar chart comparing R² scores across all regression stages.
    """
    pivot = results_df.pivot(index="Stage", columns="Model", values="R^2")
    ax = pivot.plot(kind="bar", figsize=(10, 6), colormap="coolwarm", edgecolor="white")
    plt.title("Regression R² Comparison Across Stages")
    plt.ylabel("R² Score")
    plt.xlabel("")
    plt.xticks(rotation=20, ha="right")
    plt.legend(title="Model")
    plt.tight_layout()
    if save_dir:
        plt.savefig(f"{save_dir}/regression_r2_comparison.png", dpi=150)
    plt.show()


def plot_classification_comparison(results_df: pd.DataFrame, save_dir: str = None):
    """Bar chart comparing classifier accuracy across stages."""
    plt.figure(figsize=(9, 5))
    colors = ["#d9534f" if "Before" in s else "#5cb85c" for s in results_df["Stage"]]
    bars = plt.bar(
        [f"{r['Model']}\n{r['Stage'].replace('Hyperparameter Tuning','(Tuned)').replace('Before Hyperparameter Tuning','(Baseline)')}"
         for _, r in results_df.iterrows()],
        results_df["Accuracy"],
        color=colors, edgecolor="white"
    )
    for bar, val in zip(bars, results_df["Accuracy"]):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f"{val:.1f}%", ha="center", fontsize=10)
    plt.ylabel("Accuracy (%)")
    plt.ylim(50, 100)
    plt.title("Classification Accuracy: Baseline vs Tuned")
    plt.tight_layout()
    if save_dir:
        plt.savefig(f"{save_dir}/classification_accuracy_comparison.png", dpi=150)
    plt.show()


def print_dataset_summary(df: pd.DataFrame):
    """Print a clean summary of the dataset."""
    print(f"\n{'='*50}")
    print(f"  Dataset Summary")
    print(f"{'='*50}")
    print(f"  Records       : {len(df):,}")
    print(f"  Features      : {df.shape[1] - 1}")
    print(f"  Missing values: {df.isnull().sum().sum()}")
    print(f"  Lifespan range: {df['Lifespan'].min():.1f} – {df['Lifespan'].max():.1f} hrs")
    print(f"  Lifespan mean : {df['Lifespan'].mean():.1f} hrs")
    print(f"  Below 1500hrs : {(df['Lifespan'] <= 1500).sum()} ({(df['Lifespan'] <= 1500).mean()*100:.1f}%)")
    print(f"  Above 1500hrs : {(df['Lifespan'] > 1500).sum()} ({(df['Lifespan'] > 1500).mean()*100:.1f}%)")
    print(f"{'='*50}\n")
