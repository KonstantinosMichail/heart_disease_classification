from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

def create_preprocessor():

    impute_and_encode = ['thal', 'ca']
    encode_only = ['cp', 'restecg', 'slope']

    passthrough = [
        'age', 'trestbps', 'chol', 'thalach', 'oldpeak',
        'sex', 'fbs', 'exang'
    ]

    impute_encode_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    encode_pipeline = Pipeline([
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ('imp_enc', impute_encode_pipeline, impute_and_encode),
        ('enc', encode_pipeline, encode_only),
        ('pass', 'passthrough', passthrough)
    ])

    return preprocessor