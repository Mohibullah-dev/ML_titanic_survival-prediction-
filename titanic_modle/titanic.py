import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ============================================
#   Load dataset
# ============================================
df = pd.read_csv('/home/kali/programing/detaset/train.csv')

# ===============================
# Feature Engineering
# ===============================
df["familysize"] = df["SibSp"] + df["Parch"] + 1

df["IsAlone"] = (df['familysize'] == 1).astype(int)

df["fareperperson"] = df["Fare"]/df["familysize"]

df["Dack"] = df["Cabin"].fillna("U").str[0]

df["title"] = df["Name"].str.extract(r"([A-Za-z]+)\.",expand=False)

# ===============================
# Select Features
# ===============================
features = ['Pclass', 'Sex', 'Age','Embarked', 'familysize', 'IsAlone','fareperperson', 'Dack', 'title']
x = df[features]
y = df['Survived']

# ===============================
# Train Test Split
# ===============================
x_train,x_test,y_train,y_test = train_test_split(
    x,y,
    test_size=0.2,
    random_state=42
)

# ===============================
# Column Groups
# ===============================
numaric_feature = ['Age','familysize','fareperperson']
categorical_feature = ['Sex','Embarked','Dack','title']

# ===============================
# Pipelines
# ===============================
numari_pipeline = Pipeline([
    ("imputer",SimpleImputer(strategy='mean')),
    ("scaler",MinMaxScaler())
])

chategorical_pipeline = Pipeline([
    ("imputer",SimpleImputer(strategy="most_frequent")),
    ("encoder",OneHotEncoder(sparse_output=False,handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num',numari_pipeline,numaric_feature),
    ('cat',chategorical_pipeline,categorical_feature)
])

# ===============================
# Fit Preprocessor & Transform
# ===============================
X_train_encoded = preprocessor.fit_transform(x_train)
X_test_encoded = preprocessor.transform(x_test)

# ===============================
# Column Names after One-Hot Encoding
# ===============================
all_columns = preprocessor.get_feature_names_out()

# Convert to DataFrame
X_train_encoded_df = pd.DataFrame(X_train_encoded, columns=all_columns)
X_test_encoded_df = pd.DataFrame(X_test_encoded, columns=all_columns)

# ===============================
# Final Pipeline + Model
# ===============================
model_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=500,
        max_depth=10,
        random_state=42
    ))
])
# ==============================
# Train model
# ==============================
model_pipeline.fit(x_train, y_train)

# ==============================
# Predict & Accuracy
# ==============================
preds = model_pipeline.predict(x_test)
acc = accuracy_score(y_test, preds)
print("\nModel Accuracy:", acc)

joblib.dump(model_pipeline, "titanic_model.pkl")
print("Model saved")


