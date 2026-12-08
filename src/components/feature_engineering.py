import os
import sys
import pandas as pd

from dataclasses import dataclass

from src.exceptions import CustomException
from src.logger import logging

@dataclass
class FeatureEngineeringConfig:

    members_path: str = os.path.join('data', 'raw', 'kkbox', 'members_v3.csv')
    train_path: str = os.path.join('data', 'raw', 'kkbox', 'train_v2.csv')
    transactions_path: str = os.path.join('data', 'raw', 'kkbox', 'transactions_v2.csv')
    transactions_orig_path: str = os.path.join('data', 'raw', 'kkbox', 'transactions.csv') #the original transactions path up to 28 Feb 2017
    user_logs_path: str = os.path.join('data', 'raw', 'kkbox', 'user_logs_v2.csv')
    output_path: str = os.path.join('artifacts', 'kkbox_final.parquet')
    feature_cutoff: int = 20170301 #cutoff added after analysing the dataset to confirm that transactions after March 2017 were reinstating the original churn label

class FeatureEngineering:
    def __init__(self):
        self.config = FeatureEngineeringConfig()

    def get_feb_2017_expirations(self):
        transactions = pd.read_csv(self.config.transactions_path)
        return transactions[
            (transactions['membership_expire_date'] >= 20170201) &
            (transactions['membership_expire_date'] <= 20170228)
            ].groupby('msno')['membership_expire_date'].max().rename('cutoff_date').reset_index()  #cutoff dates for every user

    def load_members_train(self):
        members = pd.read_csv(self.config.members_path) #contains member registration details
        train = pd.read_csv(self.config.train_path)     #classification train data (churn Y/n)
        return members, train

    def aggregate_transactions(self, train_ids):
        cols = ['msno', 'payment_plan_days', 'plan_list_price', 'actual_amount_paid', 'is_auto_renew', 'transaction_date', 'is_cancel']
        parts = []

        for chunk in pd.read_csv(self.config.transactions_orig_path, usecols = cols, chunksize= 2_000_000):
            chunk = chunk[chunk['msno'].isin(train_ids) & (chunk['transaction_date'] < self.config.feature_cutoff)]
            chunk = chunk.sort_values(['msno', 'transaction_date'])
            parts.append(chunk.groupby('msno').agg(
                transaction_count = ('msno', 'size'),                      #no. of transactions per user
                first_transaction_date = ('transaction_date', 'min'),
                last_transaction_date = ('transaction_date', 'max'),
                last_plan_days = ('payment_plan_days', 'last'),              #the no. of days the last plan was active per user
                last_plan_price = ('plan_list_price', 'last'),               # the last price listed to an user
                amount_sum = ('actual_amount_paid', 'sum'),            # avergae amount paid for plan per user
                auto_renew_flag = ('is_auto_renew', 'max'),                  #no. of times a user renewed his plan
                cancel_count = ('is_cancel', 'sum')
            ).reset_index())

        allparts = pd.concat(parts).sort_values(['msno', 'last_transaction_date'])
        result = allparts.groupby('msno').agg(
                transaction_count = ('transaction_count', 'sum'),                      #no. of transactions per user
                first_transaction_date = ('first_transaction_date', 'min'),
                last_transaction_date = ('last_transaction_date', 'max'),
                last_plan_days = ('last_plan_days', 'last'),              #the no. of days the last plan was active per user
                last_plan_price = ('last_plan_price', 'last'),               # the last price listed to an user
                amount_sum = ('amount_sum', 'sum'),            # avergae amount paid for plan per user
                auto_renew_flag = ('auto_renew_flag', 'max'),                  #no. of times a user renewed his plan
                cancel_count = ('cancel_count', 'sum')
        ).reset_index()

        result['avg_amount_paid'] = result['amount_sum'] / result['transaction_count']

        return result.drop(columns = 'amount_sum')

    def aggregate_user_logs(self):

        # the logs only cover March 2017 and partly overlap the renewal window
        
        chunks = []

        for chunk in pd.read_csv(self.config.user_logs_path, chunksize=1_000_000):         
            agg_chunk = chunk.groupby('msno').agg(
                total_secs = ('total_secs', 'sum'),     #total no. of seconds of music listened per user
                num_unq = ('num_unq', 'sum'),           #no. of unique songs listened by an user
                num_100 = ('num_100', 'sum'),           #no. of songs completely listened by an user
                days_active = ('date', 'count')         #total no. of days active per user
            ).reset_index()
            chunks.append(agg_chunk)

        user_logs_agg = pd.concat(chunks).groupby('msno').sum(numeric_only = True).reset_index()
        return user_logs_agg

    def merge(self, members, train, transaction_agg, user_logs_agg):  #left joining all the tables
        merged_data = train.merge(members, on = 'msno', how = 'left')
        merged_data = merged_data.merge(transaction_agg, on = 'msno', how = 'left')
        merged_data = merged_data.merge(user_logs_agg, on = 'msno', how = 'left')

        merged_data['has_prior_transactions'] = merged_data['transaction_count'].notnull().astype(int) #creates a flag for user with and without pre_march history
        merged_data['transaction_count'] = merged_data['transaction_count'].fillna(0) #treats NaN values and replaces them with 0
        merged_data['cancel_count'] = merged_data['cancel_count'].fillna(0)

        user_log_cols = ['total_secs', 'num_unq', 'num_100', 'days_active']
        merged_data[user_log_cols] = merged_data[user_log_cols].fillna(0) #removes NaN values and replaces them with 0

        return merged_data

    def start_feature_engineering(self):
        logging.info("Started feature engineering for KKBox Music service dataset")
        try:
            members, train = self.load_members_train()
            transanction_agg = self.aggregate_transactions(set(train['msno']))
            user_logs_agg = self.aggregate_user_logs()
            merged_data = self.merge(members, train, transanction_agg, user_logs_agg)

            os.makedirs(os.path.dirname(self.config.output_path), exist_ok = True)
            merged_data.to_parquet(self.config.output_path, index = False)

            logging.info(f"Feature table saved as parquet to {self.config.output_path}")
            return self.config.output_path

        except Exception as e:
            raise CustomException(e, sys)

if __name__ == '__main__':
    feature_table = FeatureEngineering()
    output_path = feature_table.start_feature_engineering()
    print(f"Done: {output_path}")