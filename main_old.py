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


# 1. Load the Data
housing = pd.read_csv('housing.csv')
housing["income_cat"] = pd.cut(
    housing["median_income"],
    bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
    labels=[1, 2, 3, 4, 5]
)

# 2. Seperate the data into train and test set
split = StratifiedShuffleSplit(n_splits=1, test_size=0.2 , random_state=42)

for train_index, test_index in split.split(housing, housing["income_cat"]):
    strat_train_set = housing.loc[train_index].drop("income_cat", axis=1)
    strat_test_set = housing.loc[test_index].drop("income_cat", axis=1)

# we will work on strat_train_data
housing = strat_train_set.copy()

# 3. List the Features and Labels
housing_labels = housing["median_house_value"].copy()
housing = housing.drop("median_house_value", axis=1)

#print(housing,housing_labels)  

num_attrb = housing.drop('ocean_proximity' , axis = 1).columns.tolist()
cat_attrb = ["ocean_proximity"]

# 4. Creating Pipelines
# For Numerical Data
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy = "median")),
    ("scaler" , StandardScaler())
])

# For Categorical Data
cat_pipeline = Pipeline([
    ("onehot" , OneHotEncoder(handle_unknown='ignore'))
])

# Creating Full Pipeline
full_pipeline = ColumnTransformer([
    ("num" , num_pipeline , num_attrb),
    ("cat", cat_pipeline, cat_attrb)
])

# 5. Transform the data
housing_prepared = full_pipeline.fit_transform(housing)
print(housing_prepared.shape)

# 6. Training model 
# From Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(housing_prepared, housing_labels)
lin_pred = lin_reg.predict(housing_prepared)
lin_rmses = -cross_val_score(lin_reg, housing_prepared, housing_labels , scoring="neg_root_mean_squared_error" , cv=10)
print(" For Linear Regression Model")
print(pd.Series(lin_rmses).describe())
#lin_rmse = root_mean_squared_error(housing_labels, lin_pred)
#print(f'The root mean square error for the Linear Regression is {lin_rmse}')

# From DecisionTreeRegressor
dec_reg =DecisionTreeRegressor()
dec_reg.fit(housing_prepared, housing_labels)
dec_pred = dec_reg.predict(housing_prepared)
dec_rmses = -cross_val_score(dec_reg , housing_prepared , housing_labels , scoring="neg_root_mean_squared_error", cv=10)
print(" For DecisionTree Regressor ")
print(pd.Series(dec_rmses).describe())
#dec_rmse = root_mean_squared_error(housing_labels,dec_pred)
#print(f'The root mean square error for the DecisionTree Regression is {dec_rmse}')

# From RandomForestRegressor
ran_dec = RandomForestRegressor()
ran_dec.fit(housing_prepared, housing_labels)
ran_pred = ran_dec.predict(housing_prepared)
ran_rmses = -cross_val_score(ran_dec , housing_prepared , housing_labels , scoring="neg_root_mean_squared_error" , cv=10)
print(" For Random Forest Regressor")
print(pd.Series(ran_rmses).describe())
#ran_rmse = root_mean_squared_error(housing_labels,ran_pred)
#print(f'The root mean square error for the RandomForest Regression is {ran_rmse}')
