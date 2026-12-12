#purpose: data preprocessing
# log1p transform (log(1 + x)) for values of LOG_COLS
# SimpleImputer is used to fill NaN values with median values for LOG_COLS and NUM_COLS
# StandardScaler is used to give mean 0 and std 1 for SMOTENC later on for LOG_COLS and NUM_COLS
# OrdinalEncoder is used to convert each category into an integer for CAT_COLS
# Pipeline creates a chain for all these steps
# ColumnTransformer applies the changes to different columns
# after these steps, split both train and test parquets into X (containing all the features) and Y (just the target) and Test (core)
# to be used later on for evaluation

import sys
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder, StandardScaler
from src.config import (
    TARGET, SEGMENT_COL, FEATURES,
    LOG_COLS, NUM_COLS, FLAG_COLS, CAT_COLS
)
from src.exceptions import CustomException
from src.logger import logging

def build_preprocessor() -> ColumnTransformer:
    log_pipe = Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    cat_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

    preprocessor = ColumnTransformer(
        transformers= [
            ("log", log_pipe, LOG_COLS),
            ("num", num_pipe, NUM_COLS),
            ("flag", "passthrough", FLAG_COLS),
            ("cat", cat_enc, CAT_COLS)
        ],
        remainder= "drop",
        verbose_feature_names_out= False
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor

def categorical_indices() -> list[int]:
    output_order = LOG_COLS + NUM_COLS + FLAG_COLS + CAT_COLS
    categorical = set(FLAG_COLS + CAT_COLS)
    return [i for i, col in enumerate(output_order) if col in categorical]

class DataTransformation:
    def initiate_data_transformation(self, train_path: str, test_path: str):
        logging.info("Data transformation initiated")
        try:
            train_df = pd.read_parquet(train_path)
            test_df = pd.read_parquet(test_path)

            x_train, y_train = train_df[FEATURES], train_df[TARGET]
            x_test, y_test = test_df[FEATURES], test_df[TARGET]
            seg_test = test_df[SEGMENT_COL]

            logging.info(f"x_train: {x_train.shape}, x_test: {x_test.shape}")
            logging.info(f"y_train: {y_train.shape}, y_test: {y_test.shape}")

            return x_train, y_train, x_test, y_test, seg_test
        except Exception as e:
            raise CustomException(e, sys)

if __name__ == "__main__":
    from src.components.data_ingestion import DataIngestionConfig

    cnfg = DataIngestionConfig()
    x_train, y_train, x_test, y_test, seg_test = DataTransformation().initiate_data_transformation(cnfg.train_path, cnfg.test_path)

    prep = build_preprocessor()
    xt = prep.fit_transform(x_train)
    xv = prep.transform(x_test)

    print("Train shape: ", xt.shape, " | Test shape: ", xv.shape)
    print("NaN cells (train, test): ", int(xt.isna().sum().sum()), int(xv.isna().sum().sum()))
    print("Categorical positions: ", categorical_indices())

    expected = LOG_COLS + NUM_COLS + FLAG_COLS + CAT_COLS
    print("List sizes (log, num, flag, cat): ", len(LOG_COLS), len(NUM_COLS), len(FLAG_COLS), len(CAT_COLS))
    print("Output columns: ", list(xt.columns))
    print("Matches config order: ", list(xt.columns) == expected)