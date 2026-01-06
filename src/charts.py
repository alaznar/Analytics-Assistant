from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def auto_charts(df: pd.DataFrame, max_categories: int = 15) -> List[Tuple[str, plt.Figure]]:
    figs: List[Tuple[str, plt.Figure]] = []

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]

    # Numeric univariate
    for c in num_cols[:6]:
        fig, ax = plt.subplots()
        sns.histplot(df[c].dropna(), kde=True, ax=ax)
        ax.set_title(f"Distribución: {c}")
        figs.append((f"Distribución: {c}", fig))

        fig, ax = plt.subplots()
        sns.boxplot(x=df[c], ax=ax)
        ax.set_title(f"Boxplot: {c}")
        figs.append((f"Boxplot: {c}", fig))

    # Categorical univariate (top K)
    for c in cat_cols[:6]:
        vc = df[c].astype("string").value_counts(dropna=True).head(max_categories)
        if vc.empty:
            continue
        fig, ax = plt.subplots()
        sns.barplot(x=vc.values, y=vc.index, ax=ax, orient="h")
        ax.set_title(f"Top categorías: {c}")
        ax.set_xlabel("count")
        ax.set_ylabel(c)
        figs.append((f"Top categorías: {c}", fig))

    # Bivariate: num-num
    if len(num_cols) >= 2:
        pairs = []
        # choose first few pairs
        for i in range(min(3, len(num_cols))):
            for j in range(i + 1, min(4, len(num_cols))):
                pairs.append((num_cols[i], num_cols[j]))
        for x, y in pairs[:4]:
            fig, ax = plt.subplots()
            sns.scatterplot(data=df, x=x, y=y, ax=ax)
            ax.set_title(f"Scatter: {x} vs {y}")
            figs.append((f"Scatter: {x} vs {y}", fig))

    # Bivariate: num-cat (boxplot)
    if num_cols and cat_cols:
        for cat in cat_cols[:2]:
            top = df[cat].astype("string").value_counts(dropna=True).head(min(max_categories, 10)).index.tolist()
            sub = df[df[cat].astype("string").isin(top)]
            for num in num_cols[:2]:
                fig, ax = plt.subplots()
                sns.boxplot(data=sub, x=num, y=cat, ax=ax, orient="h")
                ax.set_title(f"{num} por {cat} (top categorías)")
                figs.append((f"{num} por {cat}", fig))

    return figs
