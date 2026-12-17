import numpy as np
import pandas as pd

class TablePreprocessor:
    def __init__(self, columns, mean=None, std=None, unseen=None):
        self.columns = list(columns)
        self.mean = mean
        self.std = std
        self.unseen = None if unseen is None else np.asarray(unseen, dtype=bool)

    def fit(self, train):
        values = train[self.columns].apply(pd.to_numeric, errors="coerce")
        # An all-missing training feature carries no learnable information.
        # Keep it at zero in train, validation, and external cohorts.
        self.unseen = values.isna().all().to_numpy(dtype=bool)
        self.mean = values.mean().fillna(0).to_numpy(dtype=np.float32)
        self.std = values.std(ddof=0).fillna(0).to_numpy(dtype=np.float32)
        self.std[self.std < 1e-6] = 1.0
        return self

    def transform(self, frame):
        if self.mean is None or self.std is None:
            raise RuntimeError("Fit TablePreprocessor on training cases first")
        values = frame[self.columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        values = np.where(np.isfinite(values), values, self.mean)
        normalized = (values - self.mean) / self.std
        if self.unseen is not None:
            normalized[:, self.unseen] = 0.0
        return normalized

    def state_dict(self):
        state = {"columns": self.columns, "mean": self.mean.tolist(), "std": self.std.tolist()}
        if self.unseen is not None and self.unseen.any():
            state["unseen"] = self.unseen.tolist()
        return state

    @classmethod
    def from_state_dict(cls, state):
        return cls(state["columns"], np.array(state["mean"], dtype=np.float32),
                   np.array(state["std"], dtype=np.float32), state.get("unseen"))


