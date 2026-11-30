"""
Models (Weeks 3-5): the preprocessing pipeline, the turnout wrapper, two baselines, the
regression candidates, quantile "cook" models and the serving-line staffing classifiers.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src import config as C


def make_preprocessor(numeric, binary, categorical) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("bin", SimpleImputer(strategy="most_frequent"), binary),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical),
    ])


def pipe(model, categorical=C.CATEGORICAL) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(C.NUMERIC, C.BINARY, categorical)), ("model", model)])


class TurnoutRegressor(BaseEstimator, RegressorMixin):
    """Learns the turnout RATE (plates / students on a plan); predicts PLATES."""

    def __init__(self, estimator=None, population="plan_students"):
        self.estimator = estimator
        self.population = population

    def fit(self, X, y):
        rate = np.asarray(y, float) / X[self.population].to_numpy(float)
        self.estimator_ = clone(self.estimator).fit(X, rate)
        return self

    def predict(self, X):
        return self.estimator_.predict(X) * X[self.population].to_numpy(float)


class SeasonalNaive(BaseEstimator, RegressorMixin):
    """Baseline: last week's turnout for the same meal and weekday x this week's students."""

    def fit(self, X, y):
        self.fallback_ = float(np.nanmean(np.asarray(y, float) / X["plan_students"].to_numpy(float)))
        return self

    def predict(self, X):
        return (X["rate_last_week"].fillna(self.fallback_) * X["plan_students"]).to_numpy(float)


class HistoricalAverage(BaseEstimator, RegressorMixin):
    """Baseline: average turnout for the same meal, weekday and academic phase."""

    def fit(self, X, y):
        data = X.assign(_rate=np.asarray(y, float) / X["plan_students"].to_numpy(float))
        self.table_ = data.groupby(["meal", "day_of_week", "academic_phase"])["_rate"].mean()
        self.fallback_ = data.groupby("meal")["_rate"].mean()
        return self

    def predict(self, X):
        keys = pd.MultiIndex.from_frame(X[["meal", "day_of_week", "academic_phase"]])
        rate = pd.Series(self.table_.reindex(keys).to_numpy(), index=X.index)
        return (rate.fillna(X["meal"].map(self.fallback_)) * X["plan_students"]).to_numpy(float)


def regression_candidates() -> dict:
    rs = C.SEED
    return {
        "Seasonal naive (last week)": (SeasonalNaive(), None),
        "Historical average": (HistoricalAverage(), None),
        "Linear Regression": (TurnoutRegressor(pipe(LinearRegression())), None),
        "Ridge": (TurnoutRegressor(pipe(Ridge())), {"estimator__model__alpha": [0.1, 1, 10, 100]}),
        "Decision Tree": (TurnoutRegressor(pipe(DecisionTreeRegressor(random_state=rs))),
                          {"estimator__model__max_depth": [4, 8, 12, None],
                           "estimator__model__min_samples_leaf": [1, 5, 20]}),
        "Random Forest": (TurnoutRegressor(pipe(RandomForestRegressor(n_estimators=200, random_state=rs))),
                          {"estimator__model__max_depth": [None, 12], "estimator__model__min_samples_leaf": [1, 5]}),
        "Gradient Boosting": (TurnoutRegressor(pipe(HistGradientBoostingRegressor(random_state=rs))),
                              {"estimator__model__learning_rate": [0.05, 0.1],
                               "estimator__model__max_leaf_nodes": [15, 31],
                               "estimator__model__max_iter": [200, 400]}),
    }


def quantile_model(q: float, params: dict) -> TurnoutRegressor:
    """Gradient boosting that predicts the q-th quantile of plates (how much to cook)."""
    return TurnoutRegressor(pipe(HistGradientBoostingRegressor(loss="quantile", quantile=q,
                                                               random_state=C.SEED, **params)))


def slot_pipe(model) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(C.SLOT_NUMERIC, C.SLOT_BINARY, C.SLOT_CATEGORICAL)),
                     ("model", model)])


def classifier_candidates() -> dict:
    rs = C.SEED
    return {
        "Logistic Regression": (slot_pipe(LogisticRegression(max_iter=2000)), {"model__C": [0.1, 1, 10]}),
        "KNN": (slot_pipe(KNeighborsClassifier()), {"model__n_neighbors": list(range(1, 16))}),
        "Decision Tree": (slot_pipe(DecisionTreeClassifier(random_state=rs)),
                          {"model__max_depth": [2, 3, 5, 8, None]}),
        "SVM": (slot_pipe(SVC(random_state=rs)), {"model__C": [0.1, 1, 10], "model__kernel": ["linear", "rbf"]}),
    }
