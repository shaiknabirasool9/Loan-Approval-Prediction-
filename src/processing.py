import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def processdata(data):
    numer = data.select_dtypes(include=["int64", "float64"]).columns.tolist()
    object_col = data.select_dtypes(include=["object", "string"]).columns.tolist()

    numer_pipeline = Pipeline(
        steps=[
            ("numerimputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    object_pipeline = Pipeline(
        steps=[
            ("object_imputer", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    processor = ColumnTransformer(
        transformers=[
            ("numertrans", numer_pipeline, numer),
            ("objectencode", object_pipeline, object_col),
        ]
    )

    return processor