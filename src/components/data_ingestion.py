#purpose: verify the cleaning steps have been loaded on to kkbox_clean.parquet and then split the data into train and test 

import sys
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import ARTIFACTS_DIR, ID_COL, TARGET, SEGMENT_COL, FEATURES
from src.exceptions import CustomException
from src.logger import logging

@dataclass
class DataIngestionConfig:
    source_path: str = str(ARTIFACTS_DIR / "kkbox_clean.parquet")
    train_path: str = str(ARTIFACTS_DIR / "train.parquet")
    test_path: str = str(ARTIFACTS_DIR / "test.parquet")
    test_size: float = 0.2
    random_state: int = 42

class DataIngestion:
    def __init__(self):
        self.config = DataIngestionConfig

    # these rules are already in place in kkbox_clean.parquet

    # def apply_population_rules(self, df: pd.DataFrame) -> pd.DataFrame:
    #     n0 = len(df)
    #     df = df[df["transaction_count"].fillna(0) > 0]
    #     logging.info(f"Rule 1 (has pre-March history): {n0} -> {len(df)} rows")

    #     n1 = len(df)
    #     df =df[df["approx_days_to_expiry"] > -30]
    #     logging.info(f"Rule 2 (plan not ended 30+ days before cutoff): {n1} -> {len(df)} rows")
    #     return df.reset_index(drop=True)

    def initiate_data_ingestion(self):
        logging.info("Data ingestion initated")
        try:
            df = pd.read_parquet(self.config.source_path)
            logging.info(f"Loaded {df.shape} from {self.config.source_path}")

            required_cols = [ID_COL, TARGET, SEGMENT_COL] + FEATURES
            missing = [c for c in required_cols if c not in df.columns]
            if missing:
                raise ValueError(f"Columns missing from parquet: {missing}")
            if df[ID_COL].duplicated().any():
                raise ValueError("Duplicated msno found, expected one row per user")
            if df[TARGET].isna().any():
                raise ValueError("Missing values found in target")

            logging.info(f"Churn rate: {df[TARGET].mean():.4f}")

            train_df, test_df = train_test_split(
                df,
                test_size= self.config.test_size,
                stratify= df[TARGET],
                random_state= self.config.random_state
            )

            train_df.to_parquet(self.config.train_path, index=False)
            test_df.to_parquet(self.config.test_path, index=False)
            logging.info(f"Saved train: {train_df.shape} and test: {test_df.shape}")

            return self.config.train_path, self.config.test_path
        except Exception as e:
            raise CustomException(e, sys)

if __name__ == "__main__":
    DataIngestion().initiate_data_ingestion()
    