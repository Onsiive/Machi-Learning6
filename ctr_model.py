"""Kelas preprocessing dan model CTR; dipakai notebook dan aplikasi web."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

MISSING = "__MISSING__"

def normalize_category(series):
    """Samakan 5, 5.0, "5", dan " 5 " supaya input web cocok dengan data training."""
    s = series.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    return s.mask(s == "").fillna(MISSING)

class CTRPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, categorical_cols, numeric_cols=(), onehot_max=20):
        self.categorical_cols = categorical_cols
        self.numeric_cols = numeric_cols
        self.onehot_max = onehot_max

    def fit(self, X, y=None):
        self.freq_, self.onehot_, self.dropped_ = {}, {}, []
        self.medians_ = {}
        for c in self.numeric_cols:
            med = pd.to_numeric(X[c], errors="coerce").median()
            self.medians_[c] = 0.0 if pd.isna(med) else float(med)
        for c in self.categorical_cols:
            freq = normalize_category(X[c]).value_counts(normalize=True)
            if len(freq) <= 1:
                self.dropped_.append(c)
                continue
            self.freq_[c] = freq.to_dict()
            if len(freq) <= self.onehot_max:
                self.onehot_[c] = sorted(freq.index.tolist())
        self.feature_names_, self.feature_source_ = [], []
        for c in self.numeric_cols:
            self._register(c, c)
        for c in self.freq_:
            self._register(f"{c}__freq", c)
            for v in self.onehot_.get(c, []):
                self._register(f"{c}={v}", c)
        return self

    def _register(self, name, source):
        self.feature_names_.append(name)
        self.feature_source_.append(source)

    def transform(self, X):
        required = list(self.numeric_cols) + list(self.freq_)
        absent = [c for c in required if c not in X.columns]
        if absent:
            raise ValueError(f"Kolom input tidak lengkap: {absent}")
        cols = []
        for c in self.numeric_cols:
            cols.append(pd.to_numeric(X[c], errors="coerce").fillna(self.medians_[c]).to_numpy("float32"))
        for c, freq in self.freq_.items():
            s = normalize_category(X[c])
            cols.append(s.map(freq).astype("float64").fillna(0).to_numpy("float32"))
            for v in self.onehot_.get(c, []):
                cols.append((s == v).to_numpy("float32"))
        return np.column_stack(cols).astype("float32")

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)

class CTRModel:
    """Preprocessor + classifier + kalibrasi (Platt) + threshold dalam satu objek."""
    def __init__(self, name, preprocessor, classifier, calibrator, threshold):
        self.name = name
        self.preprocessor = preprocessor
        self.classifier = classifier
        self.calibrator = calibrator
        self.threshold = float(threshold)

    def predict_proba(self, X):
        raw = self.classifier.predict_proba(self.preprocessor.transform(X))[:, 1]
        return self.calibrator.predict_proba(logit(raw))[:, 1]

    def predict_records(self, records):
        probs = self.predict_proba(pd.DataFrame(records))
        return [{"predicted_class": int(p >= self.threshold),
                 "click_probability": float(p),
                 "model_name": self.name} for p in probs]
