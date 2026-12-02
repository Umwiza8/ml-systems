
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class TrainingPercentileClipper(BaseEstimator, TransformerMixin):

    def __init__(self, lower_percentile=0.01, upper_percentile=0.99):
        self.lower_percentile = lower_percentile
        self.upper_percentile = upper_percentile

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)

        self.lower_bounds_ = np.nanquantile(
            X, self.lower_percentile, axis=0
        )

        self.upper_bounds_ = np.nanquantile(
            X, self.upper_percentile, axis=0
        )

        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)

        return np.clip(
            X,
            self.lower_bounds_,
            self.upper_bounds_
        )
