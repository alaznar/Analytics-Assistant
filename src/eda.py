import json
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


def quick_eda_tables(df: pd.DataFrame, max_categories: int = 15) -> Dict[str, Any]:
    # Types & nulls
    types_nulls = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "null_count": df.isna().sum(),
            "null_pct": (df.isna().mean() * 100).round(2),
            "unique": df.nunique(dropna=True),
        }
    ).sort_values(by=["null_pct", "unique"], ascending=False)

    # Numeric describe
    num = df.select_dtypes(include=[np.number])
    numeric_desc = num.describe().T if num.shape[1] > 0 else pd.DataFrame()

    # Categorical cardinality + top values
    cat_cols = [c for c in df.columns if df[c].dtype == "object" or str(df[c].dtype).startswith("category")]
    card_rows = []
    for c in cat_cols:
        vc = df[c].astype("string").value_counts(dropna=True).head(max_categories)
        card_rows.append(
            {
                "column": c,
                "unique": int(df[c].nunique(dropna=True)),
                "top_values": ", ".join([f"{idx} ({val})" for idx, val in vc.items()]),
            }
        )
    categorical_cardinality = pd.DataFrame(card_rows).sort_values(by="unique", ascending=False) if card_rows else pd.DataFrame()

    # Correlation
    corr = None
    if num.shape[1] >= 2:
        corr = num.corr(numeric_only=True).round(3)

    return {
        "types_nulls": types_nulls,
        "numeric_desc": numeric_desc,
        "categorical_cardinality": categorical_cardinality,
        "corr": corr,
    }


def _safe_value(v):
    if pd.isna(v):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def build_dataset_profile(df: pd.DataFrame, max_sample_rows: int = 8, max_categories: int = 15) -> str:
    """
    Devuelve un JSON string compacto con:
    - shape
    - columnas: dtype, null_pct, unique, stats básicos
    - sample_rows (limitado)
    - pistas de columnas num/cat
    """
    profile: Dict[str, Any] = {}
    profile["shape"] = {"rows": int(df.shape[0]), "cols": int(df.shape[1])}

    # Column profiles
    col_profiles = []
    for c in df.columns:
        s = df[c]
        dtype = str(s.dtype)
        null_pct = float((s.isna().mean() * 100).round(3))
        unique = int(s.nunique(dropna=True))
        col_info: Dict[str, Any] = {
            "name": c,
            "dtype": dtype,
            "null_pct": null_pct,
            "unique": unique,
        }

        if pd.api.types.is_numeric_dtype(s):
            desc = s.describe()
            col_info["stats"] = {
                "min": _safe_value(desc.get("min")),
                "max": _safe_value(desc.get("max")),
                "mean": _safe_value(desc.get("mean")),
                "std": _safe_value(desc.get("std")),
                "p25": _safe_value(desc.get("25%")),
                "p50": _safe_value(desc.get("50%")),
                "p75": _safe_value(desc.get("75%")),
            }
        else:
            top = s.astype("string").value_counts(dropna=True).head(max_categories)
            col_info["top_values"] = [{ "value": _safe_value(k), "count": int(v)} for k, v in top.items()]

        col_profiles.append(col_info)

    profile["columns"] = col_profiles

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]
    profile["hints"] = {
        "numeric_columns": num_cols[:50],
        "categorical_columns": cat_cols[:50],
    }

    # Sample rows (convert to JSON-safe)
    sample = df.head(max_sample_rows).copy()
    sample = sample.replace({np.nan: None})
    profile["sample_rows"] = [
        {k: _safe_value(v) for k, v in row.items()}
        for row in sample.to_dict(orient="records")
    ]

    return json.dumps(profile, ensure_ascii=False, indent=2)
