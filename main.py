import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

def build_pipeline(num_attr , cat_attr):

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    full_pipeline = ColumnTransformer([
        ("num", num_pipeline , num_attr),
        ("cat", cat_pipeline , cat_attr)
    ])

    return full_pipeline

if not os.path.exists(MODEL_FILE):
    # lets train the model
    housing = pd.read_csv('housing.csv')
    housing["income_cat"] = pd.cut(
        housing["median_income"],
        bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
        labels=[1, 2, 3, 4, 5]
    )

    # 2. Seperate the data into train and test set
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2 , random_state=42)

    for train_index, test_index in split.split(housing, housing["income_cat"]):
        housing.loc[test_index].drop("income_cat", axis=1).to_csv("input.csv", index =False)
        housing= housing.loc[train_index].drop("income_cat", axis=1)

    housing_labels = housing["median_house_value"].copy()
    housing_features = housing.drop("median_house_value", axis=1)

    num_attr = housing_features.drop('ocean_proximity' , axis = 1).columns.tolist()
    cat_attr = ["ocean_proximity"]

    pipeline = build_pipeline(num_attr , cat_attr)
    housing_prepared = pipeline.fit_transform(housing_features)

    model = RandomForestRegressor(random_state=42)
    model.fit(housing_prepared, housing_labels)

    joblib.dump(model , MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)
    print("Model Train Successfully...  Congrats!")

else:
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv("input.csv")
    transform_data = pipeline.transform(input_data)
    predictions = model.predict(transform_data)
    input_data['median_house_value'] = predictions

    input_data.to_csv("output.csv" , index = False)
    print("Inference is Complete , result will save in output.csv")