# ==============================
# STAGE 1: LOAD THE DATA
# ==============================
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay, PrecisionRecallDisplay)
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     cross_val_score, cross_val_predict)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

main_folder = Path(__file__).parent.parent
file_path = next((main_folder / "data").glob("*.xls"))
output_folder = main_folder / "outputs"
output_folder.mkdir(exist_ok=True)

df = pd.read_excel(file_path, header=1)       # column names are on row 2
print(df.shape)

# ==============================
# STAGE 2: CLEAN THE DATA
# ==============================
df = df.drop(columns="ID")                    # only a customer number
df = df.rename(columns={"default payment next month": "DEFAULT"})
print("Missing values:", df.isna().sum().sum())
print("Repeated rows:", df.duplicated().sum())
df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})   # unexplained codes
df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

# ==============================
# STAGE 3: EXPLORE THE DATA
# ==============================
print("Overall default rate:", round(df["DEFAULT"].mean(), 3))
by_status = df.groupby("PAY_0")["DEFAULT"].mean()
by_status.plot(kind="bar", title="Default rate by September repayment status")
plt.ylabel("Share who defaulted")
plt.tight_layout()
plt.savefig(output_folder / "default_by_status.png", dpi=150)
plt.close()

# ==============================
# STAGE 4: CREATE AND SELECT FEATURES
# ==============================
pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]
paid_cols = [f"PAY_AMT{i}" for i in range(1, 7)]
df["MONTHS_LATE"] = (df[pay_cols] > 0).sum(axis=1)
df["UTILISATION"] = df["BILL_AMT1"] / df["LIMIT_BAL"]
total_bill = df[bill_cols].clip(lower=0).sum(axis=1).replace(0, np.nan)
df["PAID_SHARE"] = (df[paid_cols].sum(axis=1) / total_bill).clip(0, 2).fillna(1)

# ==============================
# STAGE 5: SPLIT AND ENCODE
# ==============================
X = df.drop(columns="DEFAULT")
y = df["DEFAULT"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
prep = ColumnTransformer(
    [("cat", OneHotEncoder(handle_unknown="ignore"), ["SEX", "EDUCATION", "MARRIAGE"])],
    remainder=StandardScaler())

# ==============================
# STAGE 6: MODELLING
# ==============================
models = {
    "Baseline": DummyClassifier(strategy="prior"),
    "Logistic regression": LogisticRegression(max_iter=3000),
    "Decision tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=10, random_state=42, n_jobs=-1),
    "Gradient boosting": HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=200, max_leaf_nodes=15, random_state=42),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fig, ax = plt.subplots(figsize=(8, 6))        # for the model comparison chart

for name, model in models.items():
    pipe = make_pipeline(prep, model)
    cv_score = cross_val_score(pipe, X_train, y_train, cv=cv,
                               scoring="average_precision").mean()
    pipe.fit(X_train, y_train)
    chance = pipe.predict_proba(X_test)[:, 1]
    flagged = chance >= 0.5
    print(f"{name:20} CV {cv_score:.3f} | "
          f"Test {average_precision_score(y_test, chance):.3f} | "
          f"Precision {precision_score(y_test, flagged, zero_division=0):.3f} | "
          f"Recall {recall_score(y_test, flagged):.3f}")
    PrecisionRecallDisplay.from_predictions(y_test, chance, name=name, ax=ax)

ax.set_title("Precision-recall curves (test data)")
fig.tight_layout()
fig.savefig(output_folder / "chart5_models.png", dpi=150)
plt.close(fig)

# ==============================
# STAGE 7: EVALUATION
# ==============================
best = make_pipeline(prep, models["Gradient boosting"])
train_chance = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
cutoff = max(np.arange(0.05, 0.71, 0.01), key=lambda c: f1_score(y_train, train_chance >= c))
best.fit(X_train, y_train)
chance = best.predict_proba(X_test)[:, 1]
flagged = chance >= cutoff
print("Cut-off:", round(cutoff, 2))
print("Precision:", round(precision_score(y_test, flagged), 3),
      "Recall:", round(recall_score(y_test, flagged), 3))
print(confusion_matrix(y_test, flagged))

result = permutation_importance(best, X_test, y_test, scoring="average_precision",
                                n_repeats=5, random_state=42)
importance = pd.Series(result.importances_mean, index=X.columns).nlargest(10)
importance[::-1].plot(kind="barh", title="Most important features")
plt.tight_layout()
plt.savefig(output_folder / "feature_importance.png", dpi=150)
plt.close()

personal = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]
simple = make_pipeline(StandardScaler(), models["Gradient boosting"])
simple.fit(X_train.drop(columns=personal), y_train)
simple_chance = simple.predict_proba(X_test.drop(columns=personal))[:, 1]
print("Without personal details:", round(average_precision_score(y_test, simple_chance), 3))
for code, label in [(1, "Men"), (2, "Women")]:
    group = X_test["SEX"] == code
    print(label, "recall:", round(recall_score(y_test[group], flagged[group]), 3),
          "precision:", round(precision_score(y_test[group], flagged[group]), 3))
X_train.assign(DEFAULT=y_train).to_csv(output_folder / "train.csv", index=False)
X_test.assign(DEFAULT=y_test).to_csv(output_folder / "test.csv", index=False)

# ==============================
# STAGE 8: MORE CHARTS
# ==============================
def save(name):
    plt.tight_layout()
    plt.savefig(output_folder / name, dpi=150)
    plt.close()

# 1. How many customers defaulted?
counts = df["DEFAULT"].value_counts().sort_index()
counts.index = ["Paid", "Defaulted"]
counts.plot(kind="bar", rot=0, title="Number of customers")
save("chart1_balance.png")

# 2. Default rate by age group
ages = pd.cut(df["AGE"], [20, 30, 40, 50, 60, 80],
              labels=["21-30", "31-40", "41-50", "51-60", "61+"])
df.groupby(ages, observed=True)["DEFAULT"].mean().plot(
    kind="bar", rot=0, title="Default rate by age group")
plt.ylabel("Share who defaulted")
save("chart2_age.png")

# 3. Default rate by education
education = df["EDUCATION"].map(
    {1: "Graduate school", 2: "University", 3: "High school", 4: "Others"})
df.groupby(education)["DEFAULT"].mean().plot(
    kind="bar", rot=0, title="Default rate by education")
plt.ylabel("Share who defaulted")
save("chart3_education.png")

# 4. Credit limit: those who paid compared with those who defaulted
for value, label in [(0, "Paid"), (1, "Defaulted")]:
    plt.hist(df.loc[df["DEFAULT"] == value, "LIMIT_BAL"], bins=30,
             range=(0, 600000), density=True, alpha=0.6, label=label)
plt.title("Credit limit by outcome")
plt.xlabel("Credit limit (NT dollars, up to 600,000)")
plt.ylabel("Density")
plt.legend()
save("chart4_limit.png")

# 6. Right and wrong predictions of the final model
ConfusionMatrixDisplay.from_predictions(
    y_test, flagged, display_labels=["Paid", "Defaulted"], cmap="Blues")
plt.title("Final model on test data")
save("chart6_confusion.png")
print("Charts saved in", output_folder)