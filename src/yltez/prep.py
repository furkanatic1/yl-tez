"""Ön işleme (ANALYSIS_PLAN §5, K36, K39). Sadece eğitim verisine uyarlanır."""
from __future__ import annotations

import numpy as np
import pandas as pd

NUM_PREFIX = ("f_", "w_", "b_")
CAT_PREFIX = ("c_",)


class Prep:
    def __init__(self, top_k: int = 20, nan_max: float = 0.95, clip: float = 10.0):
        self.top_k, self.nan_max, self.clip = top_k, nan_max, clip

    def fit(self, df: pd.DataFrame) -> "Prep":
        num = [c for c in df.columns if c.startswith(NUM_PREFIX)]
        cat = [c for c in df.columns if c.startswith(CAT_PREFIX)]
        X = df[num].apply(pd.to_numeric, errors="coerce").astype("float64").replace([np.inf, -np.inf], np.nan)
        self.inf_cols = [c for c in num if np.isinf(pd.to_numeric(df[c], errors="coerce").astype("float64")).any()]
        nan = X.isna().mean()
        nun = X.nunique(dropna=True)
        self.dropped = sorted(set(nan[nan > self.nan_max].index) | set(nun[nun <= 1].index))
        # protokol logu varlık göstergesi: atılan ama NaN olmayan değeri bulunan sütunlar için "var mı"
        self.presence = [c for c in num if c in self.dropped and 0 < nan[c] < 1]
        self.num = [c for c in num if c not in self.dropped]
        Xn = X[self.num]
        self.missing_ind = [c for c in self.num if Xn[c].isna().any()]
        self.log_cols = [c for c in self.num if Xn[c].min(skipna=True) >= 0]
        Xt = self._log(Xn)
        self.median = Xt.median()
        Xt = Xt.fillna(self.median)
        q1, q3 = Xt.quantile(0.25), Xt.quantile(0.75)
        iqr = (q3 - q1)
        sd = Xt.std().replace(0, 1.0)
        self.center, self.scale = Xt.median(), iqr.where(iqr > 0, sd)
        self.cats = {}
        for c in cat:
            vc = df[c].astype(object).fillna("<NA>").value_counts()
            self.cats[c] = list(vc.index[: self.top_k])
        self.columns_ = self.transform(df.head(1)).columns.tolist()
        return self

    def _log(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c in self.log_cols:
            X[c] = np.log1p(X[c].clip(lower=0))
        return X

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df.reindex(columns=self.num).apply(pd.to_numeric, errors="coerce").astype("float64").replace([np.inf, -np.inf], np.nan)
        parts = []
        miss = X[self.missing_ind].isna().astype("float32").add_suffix("__isna") if self.missing_ind else None
        Xt = self._log(X).fillna(self.median)
        Xt = ((Xt - self.center) / self.scale).clip(-self.clip, self.clip).astype("float32")
        parts.append(Xt)
        if miss is not None:
            parts.append(miss)
        if self.presence:
            pres = df.reindex(columns=self.presence).notna().astype("float32").add_suffix("__present")
            parts.append(pres)
        for c, vals in self.cats.items():
            v = df[c].astype(object).fillna("<NA>") if c in df else pd.Series("<NA>", index=df.index)
            v = v.where(v.isin(vals), "__other__")
            oh = pd.get_dummies(pd.Categorical(v, categories=vals + ["__other__"]), prefix=c, dtype="float32")
            oh.index = df.index
            parts.append(oh)
        out = pd.concat(parts, axis=1)
        if hasattr(self, "columns_"):
            out = out.reindex(columns=self.columns_, fill_value=0.0)
        return out
