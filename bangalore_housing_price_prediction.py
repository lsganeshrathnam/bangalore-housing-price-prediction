
# Bangalore Housing Price Prediction

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, ShuffleSplit
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
import pickle
import json

# Setup
pd.options.display.max_columns = None
pd.set_option('display.max_rows', 500)
matplotlib.rcParams["figure.figsize"] = (10,5)

# Read the data
housing = pd.read_csv("Bengaluru_House_Data.csv")

# Handle missing values
housing_clean = housing.dropna(thresh=7).copy()
housing_clean["location"] = housing_clean["location"].fillna("Anantapura")

# Feature engineering
housing_clean["bhk"] = housing_clean["size"].apply(lambda x: int(x.split(" ")[0]) if pd.notnull(x) else np.nan)

def fcnIsFloat(x):
    try:
        float(x)
        return True
    except:
        return False

def fcnConvertToSqFt(x, metric):
    conversions = {
        "Acres": 43560, "Cents": 435.6, "Grounds": 2400, "Guntha": 1088.98,
        "Perch": 272.25, "Sq. Meter": 10.7639, "Sq. Yards": 9
    }
    return x * conversions.get(metric, np.nan)

def fcnExtractTotalSqft(x):
    try:
        if '-' in x:
            return np.mean(list(map(float, x.split('-'))))
        elif fcnIsFloat(x):
            return float(x)
        else:
            for i in range(len(x)-1, -1, -1):
                if fcnIsFloat(x[:i]):
                    return fcnConvertToSqFt(float(x[:i]), x[i:].strip())
    except:
        return np.nan

housing_clean["sqft"] = housing_clean["total_sqft"].apply(lambda x: fcnExtractTotalSqft(str(x)))

# Fill remaining missing values
bhk_groupby_bathroom = housing_clean.groupby("bhk")["bath"].value_counts()
housing_clean["bath"] = housing_clean.apply(lambda row: bhk_groupby_bathroom[row["bhk"]].idxmax() if pd.isnull(row["bath"]) else row["bath"], axis=1)
bhk_groupby_balcony = housing_clean.groupby("bhk")["balcony"].value_counts()
housing_clean["balcony"] = housing_clean.apply(
    lambda row: bhk_groupby_balcony.get(row["bhk"]).idxmax()
    if pd.isnull(row["balcony"]) and row["bhk"] in bhk_groupby_balcony.index.get_level_values(0)
    else row["balcony"],
    axis=1
)

# Drop unneeded columns
housing_clean.drop(["society", "size", "total_sqft"], axis=1, inplace=True)

# Clean and group location
housing_clean["location"] = housing_clean["location"].apply(lambda x: x.strip())
location_counts = housing_clean["location"].value_counts()
housing_clean["location"] = housing_clean["location"].apply(lambda x: "Other" if location_counts[x] <= 10 else x)

# Additional feature engineering
housing_clean["price_per_sqft"] = housing_clean["price"] * 100000 / housing_clean["sqft"]
housing_clean["sqft_per_bhk"] = housing_clean["sqft"] / housing_clean["bhk"]

# Remove outliers
housing_clean = housing_clean[(housing_clean["sqft_per_bhk"] >= 300) & (housing_clean["sqft_per_bhk"] <= 1200)]
housing_clean = housing_clean[housing_clean["sqft"] <= 6000]
housing_clean = housing_clean[housing_clean["price_per_sqft"] <= 20000]

# Remove inconsistent BHK pricing
def remove_bhk_outliers(df):
    exclude_indices = np.array([])
    for location, location_df in df.groupby('location'):
        bhk_stats = {}
        for bhk, bhk_df in location_df.groupby('bhk'):
            bhk_stats[bhk] = {
                'mean': np.mean(bhk_df.price_per_sqft),
                'std': np.std(bhk_df.price_per_sqft),
                'count': bhk_df.shape[0]
            }
        for bhk, bhk_df in location_df.groupby('bhk'):
            stats = bhk_stats.get(bhk-1)
            if stats and stats['count'] > 5:
                exclude_indices = np.append(exclude_indices, bhk_df[bhk_df.price_per_sqft < stats['mean']].index.values)
    return df.drop(exclude_indices, axis='index')

housing_clean = remove_bhk_outliers(housing_clean)
housing_clean = housing_clean[housing_clean.bath < housing_clean.bhk + 2]

# Drop correlated features
price = housing_clean["price"]
housing_clean.drop(["price", "price_per_sqft", "sqft_per_bhk", "balcony"], axis=1, inplace=True)

# Most common values, used by the API when a request leaves these out
defaults = {
    "availability": housing_clean["availability"].mode()[0],
    "area_type": housing_clean["area_type"].mode()[0],
}

# Encode categorical variables
le1, le2, le3 = LabelEncoder(), LabelEncoder(), LabelEncoder()
housing_clean["availability"] = le1.fit_transform(housing_clean["availability"])
housing_clean["area_type"] = le2.fit_transform(housing_clean["area_type"])
housing_clean["location"] = le3.fit_transform(housing_clean["location"])

# One-hot encoding
ohe = OneHotEncoder()
encoded = ohe.fit_transform(housing_clean[["availability", "area_type", "location"]])
encoded_df = pd.DataFrame(encoded.toarray(), columns=ohe.get_feature_names_out())

# Scale numeric features
num_features = housing_clean[["sqft", "bhk", "bath"]]
scaler = StandardScaler()
scaled_num = pd.DataFrame(scaler.fit_transform(num_features), columns=num_features.columns)

# Combine all features
housing_for_model = pd.concat([scaled_num.reset_index(drop=True), encoded_df.reset_index(drop=True)], axis=1)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(housing_for_model, price, test_size=0.2, random_state=42)

# Model training
xgb_model = XGBRegressor()
xgb_model.fit(X_train, y_train)
print("Model R^2 score:", xgb_model.score(X_test, y_test))

# Save model and metadata
with open("bangalore_price_model.pkl", "wb") as f:
    pickle.dump(xgb_model, f)

columns = {
    "data_columns": list(housing_for_model.columns)
}

with open("columns.json", "w") as f:
    json.dump(columns, f)

# Save the fitted preprocessing so the API transforms requests exactly as in training
preprocessing = {
    "availability_encoder": le1,
    "area_type_encoder": le2,
    "location_encoder": le3,
    "onehot_encoder": ohe,
    "scaler": scaler,
    "defaults": defaults,
}

with open("preprocessing.pkl", "wb") as f:
    pickle.dump(preprocessing, f)
