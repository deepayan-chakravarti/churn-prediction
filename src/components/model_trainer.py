# purpose: 

import sys
import time
from dataclasses import dataclass

import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import OneHotEncoder

from src.exceptions import CustomException
from src.logger import logging
from src.config import ROOT_DIR, CAT_COLS
from src.components.data_ingestion import DataIngestionConfig
from src.components.data_transformation import DataTransformation, build_preprocessor

SCORING = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "log_loss": "neg_log_loss"
}

@dataclass
class ModelTrainerConfig:
    sample_rows: int = 150_000
    n_splits: int = 5
    random_state: int = 42
    experiment_name: str = "kkbox-churn-pred"
    tracking_uri: str = f"sqlite:///{(ROOT_DIR / 'mlflow.db').as_posix()}"

def one_hot_cat() -> ColumnTransformer:
    return ColumnTransformer(
        [("ohe", OneHotEncoder(handle_unknown="ignore"), CAT_COLS)],
        remainder= "passthrough",
        verbose_feature_names_out= False
    )

def get_models(seed: int) -> dict:
    return {
        "logistic_regression": Pipeline([
            ("prep", build_preprocessor()),
            ("ohe", one_hot_cat()),
            ("model", LogisticRegression(max_iter=1000))
        ]),
        "random_forest": Pipeline([
            ("prep", build_preprocessor()),
            ("model", RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=50,
                n_jobs=1,
                random_state=seed
            ))
        ]),
        "xgboost": Pipeline([
            ("prep", build_preprocessor()),
            ("model", XGBClassifier(
                n_estimators=400,
                learning_rate = 0.1,
                max_depth = 6,
                subsample = 0.8, 
                colsample_bytree = 0.8,
                tree_method = "hist",
                eval_metric = "logloss",
                n_jobs = 1,
                random_state = seed 
            ))
        ])
    }

class ModelTrainer:
    def __init__(self):
        self.config = ModelTrainerConfig()

    def run_baselines(self, x_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
        logging.info("Baseline comparison initiated")
        try:
            cnfg = self.config
            mlflow.set_tracking_uri(cnfg.tracking_uri)
            mlflow.set_experiment(cnfg.experiment_name)

            x_s, _, y_s, _ = train_test_split(
                x_train, y_train, train_size=cnfg.sample_rows, stratify=y_train, random_state=cnfg.random_state
            )

            cv = StratifiedKFold(n_splits=cnfg.n_splits, shuffle=True, random_state=cnfg.random_state)
            logging.info(f"CV sample: {x_s.shape} | Churn rate: {y_s.mean():.4f}")

            rows = []
            for name, pipe in get_models(cnfg.random_state).items():
                with mlflow.start_run(run_name = f"baseline_{name}"):
                    start = time.time()
                    result = cross_validate(pipe, x_s, y_s, cv = cv, scoring = SCORING, n_jobs= 1)
                    metrics = {
                        "pr_auc": result["test_pr_auc"].mean(),
                        "pr_auc_std": result["test_pr_auc"].std(),
                        "roc_auc": result["test_roc_auc"].mean(),
                        "log_loss": -result["test_log_loss"].mean(),
                        "cv_seconds": time.time - start
                    }

                    mlflow.log_params({
                        "arm": "baseline",
                        "model": name,
                        "sample_rows": cnfg.sample_rows,
                        "cv_folds": cnfg.n_splits
                    })

                    mlflow.log_metrics(metrics)

                    rows.append({
                        "model": name,
                        **metrics
                    })
                    logging.info(f"{name}: {metrics}")

            return pd.DataFrame(rows).sort_values("pr_auc", ascending= False)
        except Exception as e:
            raise CustomException(e, sys)

if __name__ == "__main__":
    cnfg = DataIngestionConfig()
    x_train, y_train, *_ = DataTransformation().initiate_data_transformation(cnfg.train_path, cnfg.test_path)
    results = ModelTrainer().run_baselines(x_train, y_train)
    print(results.round(4).to_string(index= False))
    print("No-skill PR-AUC (churn rate): ", round(float(y_train.mean()), 4))