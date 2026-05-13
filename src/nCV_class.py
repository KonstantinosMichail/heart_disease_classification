from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np
import pandas as pd


class RepeatedNestedCrossValidation:

    def __init__(self, dataset, estimators, grid,
                 nCV_rounds=10, outer_folds=5, inner_folds=3,
                 seed=42):

        self.dataset = dataset
        self.estimators = estimators
        self.grid = grid

        self.nCV_rounds = nCV_rounds
        self.outer_folds = outer_folds
        self.inner_folds = inner_folds
        self.seed = seed


    def run(self, preprocessor, compute_metrics, use_inner_cv=True):

        X = self.dataset.drop(columns=["num"])
        y = self.dataset["num"]

        all_results = []

        # repeat experiment multiple times for stability
        for r in range(self.nCV_rounds):

            outer_cv = StratifiedKFold(
                n_splits=self.outer_folds,
                shuffle=True,
                random_state=self.seed + r
            )

            # outer evaluation loop
            for train_idx, test_idx in outer_cv.split(X, y):

                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

                for name, model in self.estimators.items():

                    pipeline = Pipeline([
                        ("preprocessor", preprocessor),
                        ("classifier", model)
                    ])

                    
                    # hyperparameter tuning (optional)                    
                    if use_inner_cv:

                        inner_cv = StratifiedKFold(
                            n_splits=self.inner_folds,
                            shuffle=True,
                            random_state=self.seed
                        )

                        grid_search = GridSearchCV(
                            estimator=pipeline,
                            param_grid=self.grid[name],
                            cv=inner_cv,
                            scoring="roc_auc",
                            n_jobs=1
                        )

                        grid_search.fit(X_train, y_train)
                        best_model = grid_search.best_estimator_

                    # baseline mode (no tuning)
                    else:
                        best_model = pipeline
                        best_model.fit(X_train, y_train)

                    # make predictions on test fold
                    y_pred = best_model.predict(X_test)

                    if hasattr(best_model, "predict_proba"):
                        y_prob = best_model.predict_proba(X_test)[:, 1]
                    else:
                        y_prob = best_model.decision_function(X_test)

                    # evaluate performance
                    metrics = compute_metrics(y_test, y_pred, y_prob)

                    metrics["model"] = name
                    metrics["round"] = r
                    metrics["mode"] = "nested" if use_inner_cv else "baseline"

                    all_results.append(metrics)

        return all_results
    


# Feature Selection (model-agnostic)
class TopKSelector(BaseEstimator, TransformerMixin):

    def __init__(self, k=8):
        self.k = k

    def fit(self, X, y=None):

        # variance-based importance
        variances = np.var(X, axis=0)

        # top-k feature indices
        self.selected_idx_ = np.argsort(
            variances
        )[::-1][:self.k]

        return self

    def transform(self, X):

        return X[:, self.selected_idx_]

    def get_support(self):

        return self.selected_idx_



# Nested CV and Feature Selection
class RepeatedNestedCrossValidationFS:

    def __init__(
        self,
        dataset,
        estimators,
        grid,
        nCV_rounds=10,
        outer_folds=5,
        inner_folds=3,
        seed=42,
        top_k_features=8
    ):

        self.dataset = dataset
        self.estimators = estimators
        self.grid = grid

        self.nCV_rounds = nCV_rounds
        self.outer_folds = outer_folds
        self.inner_folds = inner_folds

        self.seed = seed

        self.top_k_features = top_k_features

        # feature stability tracking
        self.feature_counts = {}


    
    def run(self, preprocessor, compute_metrics, use_inner_cv=True):

        X = self.dataset.drop(columns=["num"])
        y = self.dataset["num"]

        all_results = []

        # repeated nested CV
        for r in range(self.nCV_rounds):

            outer_cv = StratifiedKFold(
                n_splits=self.outer_folds,
                shuffle=True,
                random_state=self.seed + r
            )

            # outer loop
            for train_idx, test_idx in outer_cv.split(X, y):

                X_train = X.iloc[train_idx]
                X_test = X.iloc[test_idx]

                y_train = y.iloc[train_idx]
                y_test = y.iloc[test_idx]

                # evaluate every model
                for name, model in self.estimators.items():
                                                            
                    pipeline = Pipeline([
                        ("preprocessor", preprocessor),
                        ("selector", TopKSelector(
                            k=self.top_k_features
                        )),
                        ("classifier", model)
                    ])

                    
                    # Inner CV and Grid Search
                    if use_inner_cv:

                        inner_cv = StratifiedKFold(
                            n_splits=self.inner_folds,
                            shuffle=True,
                            random_state=self.seed
                        )

                        grid_search = GridSearchCV(
                            estimator=pipeline,
                            param_grid=self.grid[name],
                            cv=inner_cv,
                            scoring="roc_auc",
                            n_jobs=1,
                            error_score="raise"
                        )

                        grid_search.fit(X_train, y_train)

                        best_model = grid_search.best_estimator_

                    
                    # baseline mode (no tuning)                    
                    else:

                        best_model = pipeline

                        best_model.fit(X_train, y_train)

                    
                    # Feature Tracking                    
                    selector = best_model.named_steps["selector"]

                    selected_idx = selector.get_support()

                    feature_names = (
                        best_model.named_steps[
                            "preprocessor"
                        ].get_feature_names_out()
                    )

                    selected_features = [
                        feature_names[i]
                        for i in selected_idx
                    ]

                    for f in selected_features:

                        self.feature_counts[f] = (
                            self.feature_counts.get(f, 0) + 1
                        )

                    
                    # Predictions                    
                    y_pred = best_model.predict(X_test)

                    if hasattr(best_model, "predict_proba"):

                        y_prob = best_model.predict_proba(
                            X_test
                        )[:, 1]

                    else:

                        y_prob = best_model.decision_function(
                            X_test
                        )
                    
                    # Metrics                    
                    metrics = compute_metrics(
                        y_test,
                        y_pred,
                        y_prob
                    )

                    metrics["model"] = name
                    metrics["round"] = r

                    metrics["mode"] = (
                        "nested_fs"
                        if use_inner_cv
                        else "baseline_fs"
                    )

                    all_results.append(metrics)

        return all_results


    
    # Feature frequency    
    def get_feature_frequency(self):

        total_runs = (
            self.nCV_rounds *
            self.outer_folds *
            len(self.estimators)
        )

        if total_runs == 0:
            return {}

        return {
            feature: round(count / total_runs, 2)
            for feature, count in self.feature_counts.items()
        }