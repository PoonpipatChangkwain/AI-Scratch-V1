from scr.datasets.base import BaseDataset
from scr.unitls.model_utils import TASK_TYPE
import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder
from typing import List, Tuple
class House_Advance(BaseDataset):
    '''
    Ames Housing Dataset (House Prices - Advanced Regression Techniques)
    Source: https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data

    Number of instances: 1460
    Number of features: 79 (excluding 'Id' and target 'SalePrice')
    Target: SalePrice (continuous)

    Notes:
        - Basic cleaning is applied in `clean_data` (impute common NaNs, label-encode categoricals).
        - `load` returns data in numpy arrays (`self.X`, `self.y`) and populates metadata like `cat_features`, `num_features`, and `cardinalities`.
    '''

    def __init__(self, args):
        super(House_Advance, self).__init__(args)
        self.is_data_loaded = False
        self.tmp_file_names = ['data_house.csv']
        self.name = 'house_advance'
        self.task_type = TASK_TYPE.REGRESSION

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Simple cleaning & label-encoding heuristic for Ames Housing dataset.

        Steps:
            - Fill common categorical NaNs with 'None'.
            - Impute numeric NaNs: LotFrontage by neighborhood median then global median; other numeric cols by median.
            - Fill basement/garage related numeric NaNs with 0 where appropriate.
            - Label-encode categorical columns (object dtype and low-cardinality numeric features).
        Returns cleaned DataFrame.
        """
        df = df.copy()

        # fill categorical NaNs that mean absence
        fill_none = [
            'PoolQC', 'Fence', 'MiscFeature', 'Alley', 'FireplaceQu',
            'MasVnrType', 'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
            'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2'
        ]
        for c in fill_none:
            if c in df.columns:
                df[c] = df[c].fillna('None')

        # numeric specifics
        if 'MasVnrArea' in df.columns:
            df['MasVnrArea'] = df['MasVnrArea'].fillna(0)

        if 'LotFrontage' in df.columns and 'Neighborhood' in df.columns:
            df['LotFrontage'] = df.groupby('Neighborhood')['LotFrontage']\
                                  .transform(lambda x: x.fillna(x.median()))
            df['LotFrontage'] = df['LotFrontage'].fillna(df['LotFrontage'].median())

        if 'GarageYrBlt' in df.columns:
            df['GarageYrBlt'] = df['GarageYrBlt'].fillna(0)

        bsmt_num = ['BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF', 'BsmtFullBath', 'BsmtHalfBath']
        for c in bsmt_num:
            if c in df.columns:
                df[c] = df[c].fillna(0)

        if 'Electrical' in df.columns:
            df['Electrical'] = df['Electrical'].fillna(df['Electrical'].mode().iloc[0])

        # remaining numeric columns -> median
        num_cols = df.select_dtypes(include=['number']).columns.tolist()
        for c in num_cols:
            if df[c].isna().sum() > 0:
                df[c] = df[c].fillna(df[c].median())

        # identify categorical columns: object dtype + low-cardinality numeric
        cat_cols = df.select_dtypes(include=['object']).columns.tolist()
        for c in df.select_dtypes(include=['number']).columns:
            if c in ['Id', 'SalePrice']:
                continue
            if df[c].nunique() <= 20:
                cat_cols.append(c)
        # preserve order / unique
        cat_cols = list(dict.fromkeys(cat_cols))

        # label encode per-column and store encoders
        encoders = {}
        for c in cat_cols:
            le = LabelEncoder()
            df[c] = df[c].astype(str)
            df[c] = le.fit_transform(df[c])
            encoders[c] = le
        self._encoders = encoders

        return df

    def load(self) -> None:
        """Load CSV, clean it, and set dataset attributes used by training code."""
        # build path
        path = self.data_path
        # support either a directory + tmp_file_names or a full path
        if hasattr(self, 'tmp_file_names') and isinstance(self.tmp_file_names, list):
            path = os.path.join(self.data_path, self.tmp_file_names[0]) if os.path.isdir(self.data_path) else self.tmp_file_names[0]

        data = pd.read_csv(path)
        self.raw_df = data.copy()

        data = self.clean_data(data)

        # target
        self.y = data['SalePrice'].to_numpy()

        # features
        X_df = data.drop(columns=['Id', 'SalePrice'], errors='ignore')
        self.X_df = X_df
        self.X = X_df.to_numpy()

        self.N, self.D = self.X.shape

        # categorical / numerical feature indices
        cat_cols = [c for c in X_df.columns if c in self._encoders]
        self.cat_features = [int(X_df.columns.get_loc(c)) for c in cat_cols]
        self.num_features = [i for i in range(self.D) if i not in self.cat_features]

        # cardinalities for categorical features
        self.cardinalities = [(idx, int(X_df.iloc[:, idx].nunique())) for idx in self.cat_features]

        self.num_or_cat = {idx: (idx in self.num_features) for idx in range(self.D)}

        self.is_loaded = True
        self.is_data_loaded = True
