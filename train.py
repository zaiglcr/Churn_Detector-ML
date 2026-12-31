import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import precision_score, recall_score
import matplotlib.pyplot as plt

# 1. load and clean
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")  
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
df = df.drop(columns=['customerID'])
df['Churn'] = df['Churn'].str.strip().str.lower().map({'yes': 1, 'no': 0})
df = pd.get_dummies(df, drop_first=True, dtype=int)

# 2. split
X = df.drop(columns=['Churn'])
y = df['Churn']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. drop TotalCharges here
X_train = X_train.drop(columns=['TotalCharges'])
X_test = X_test.drop(columns=['TotalCharges'])

# 4. train
model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1))
model.fit(X_train, y_train)

# 5. check the 0.3 threshold on training data
train_prob = cross_val_predict(
    model, X_train, y_train, cv=5, method='predict_proba'
)[:, 1]
pred = (train_prob >= 0.3).astype(int)
print("precision:", precision_score(y_train, pred))
print("recall:", recall_score(y_train, pred))

# 6. feature weights
weights = pd.Series(model[-1].coef_[0], index=X_train.columns).sort_values()
print(weights.head(5))
print(weights.tail(5))


top = pd.concat([weights.head(5), weights.tail(5)])
top.plot(kind='barh')
plt.title('Factors linked to churn')
plt.xlabel('Weight (negative = lower risk)')
plt.tight_layout()
plt.savefig('churn_factors.png')
plt.show()

import joblib

raw = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')   
raw = raw.drop(columns=['customerID', 'Churn', 'TotalCharges'])
options = {c: sorted(raw[c].unique().tolist())
           for c in raw.columns if c not in ['tenure', 'MonthlyCharges']}

joblib.dump({'model': model, 'columns': list(X_train.columns),
             'options': options}, 'churn_model.joblib')