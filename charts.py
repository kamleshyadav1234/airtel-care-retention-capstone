import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def chart_city_bar(tickets):
    metros = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
    closed = tickets[tickets["resolution_hours"].notna() & tickets["city"].isin(metros)]
    means = closed.groupby("city")["resolution_hours"].mean().reindex(metros)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values, color=["#1f77b4", "#ff7f0e", "#d62728", "#2ca02c"])
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_title(f"Mean Resolution Time Across 4 Metro Cities (Highest: Hyderabad {means['Hyderabad']:.1f}h)")
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    closed = tickets[tickets["resolution_hours"].notna()]
    med = closed["resolution_hours"].median()

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(closed["resolution_hours"], bins=20, color="#2b5c8f", edgecolor="white")
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Ticket Count")
    ax.set_title(f"Distribution of Resolution Hours (n={len(closed)}, Median={med:.1f}h)")
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    num_df = features.select_dtypes(include=["number"])
    corr = num_df.corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
    ax.set_title(f"Feature Correlation Matrix Across {num_df.shape[1]} Numeric Columns")
    fig.tight_layout()
    return fig
