
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

def test_python_environment():
    assert 1 + 1 == 2

def test_churn_target_values():
    df = pd.read_csv("set2_telecom_churn.csv")
    assert "churn" in df.columns
    assert set(df["churn"].astype(str).str.lower().unique()).issubset({"yes", "no"})

def test_model_performance():
    df = pd.read_csv("set2_telecom_churn.csv")
    df = df.drop_duplicates()
    df["churn"] = df["churn"].astype(str).str.lower()
    df = df[df["churn"].isin(["yes", "no"])]

    y = df["churn"].map({"yes": 1, "no": 0})
    X = df.drop(columns=["churn"])

    numeric = X.select_dtypes(include="number").columns
    categorical = X.select_dtypes(exclude="number").columns

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100, random_state=42
        ))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, zero_division=0)

    print("Model Accuracy:", accuracy)
    print("Model F1 Score:", f1)

    assert accuracy >= 0.70
    assert f1 >= 0.30
