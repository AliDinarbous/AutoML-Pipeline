import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import KNNImputer
from sklearn.base import BaseEstimator, TransformerMixin
import automl.tuple as t
import automl.data_info as Di
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# classe pour traiter les outliers (on les remplace par median)
class IQRTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        # Sélectionner uniquement les colonnes numériques (exclure bool et category)
        self.num_cols_ = X.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns
        if len(self.num_cols_) > 0:
            self.q1_ = X[self.num_cols_].quantile(0.25)
            self.q3_ = X[self.num_cols_].quantile(0.75)
            self.median_ = X[self.num_cols_].median()
        else:
            self.q1_ = None
            self.q3_ = None
            self.median_ = None
        return self

    def transform(self, X):
        X = X.copy()
        if self.median_ is None or len(self.num_cols_) == 0:
            return X
        for col in self.num_cols_:
            if col in X.columns:
                iqr = self.q3_[col] - self.q1_[col]
                lower = self.q1_[col] - 1.5 * iqr
                upper = self.q3_[col] + 1.5 * iqr

                X[col] = X[col].apply(
                    lambda v: self.median_[col] if (pd.notna(v) and (v < lower or v > upper)) else v
                )
        return X


# Transformateur pour convertir les catégorielles en numériques
class CategoricalEncoder(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.cat_cols_ = X.select_dtypes(include=['category', 'object']).columns.tolist()
        self.bool_cols_ = X.select_dtypes(include=['bool']).columns.tolist()
        self.encoders_ = {}
        for col in self.cat_cols_:
            unique_vals = X[col].dropna().unique()
            self.encoders_[col] = {val: idx for idx, val in enumerate(unique_vals)}
        return self
    
    def transform(self, X):
        X = X.copy()
        # Convertir les colonnes catégorielles
        for col in self.cat_cols_:
            if col in X.columns:
                # Convertir d'abord en object pour éviter les problèmes avec Categorical
                X[col] = X[col].astype(object)
                # Mapper les valeurs
                mapped = X[col].map(self.encoders_.get(col, {}))
                # Remplacer les NaN par -1
                X[col] = mapped.fillna(-1).astype(float)
        # Convertir les booléens en int
        for col in self.bool_cols_:
            if col in X.columns:
                X[col] = X[col].astype(int)
        return X


# creation de la pipeline qu'on va fiter (fit) sur le train et appliquer a tout autre corpus 
def build_preprocessing_pipeline():
    return Pipeline(steps=[
        ("cat_encoder", CategoricalEncoder()),
        ("outliers", IQRTransformer()),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])



def data_preparation(data : pd.DataFrame) -> t.Data_set:

    # suprimmer les doublons
    data = data.drop_duplicates()

    # recuprer les labels et les features
    x = data.filter(like="feature")
    y = data.filter(like="target")

    #Spit des données en 3 -> 70, 15 et 15 
    x_train, x_valid, y_train, y_valid = train_test_split(x, y, test_size=0.3, random_state=1)
    x_valid, x_test, y_valid, y_test = train_test_split(x_valid, y_valid, test_size=0.5, random_state=1)

    # Pipeline
    preprocessing = build_preprocessing_pipeline()

    # fit sur le train
    preprocessing.fit(x_train)
    
    # Transform partout
    x_train_t = preprocessing.transform(x_train)
    x_valid_t = preprocessing.transform(x_valid)
    x_test_t  = preprocessing.transform(x_test)

    # Remettre en DataFrame
    x_train_t = pd.DataFrame(x_train_t, columns=x.columns)
    x_valid_t = pd.DataFrame(x_valid_t, columns=x.columns)
    x_test_t  = pd.DataFrame(x_test_t,  columns=x.columns)

    # Equilibre et type de problem
    type_problem, equilibre_labels = Di.data_info(data)

    data_set = t.Data_set(
        x_train_t,
        y_train,
        x_valid_t,
        y_valid,
        x_test_t,
        y_test,
        type_problem,
        equilibre_labels,
        preprocessing
    )

    return data_set








