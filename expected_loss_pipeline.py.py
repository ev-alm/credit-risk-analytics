import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Load data
df = pd.read_csv("Task 3 and 4_Loan_Data.csv")
df = df.dropna()

# Target column
target_col = df.columns[-1]

X = df.drop(columns=[target_col])
y = df[target_col]

# Encode categorical variables
X = pd.get_dummies(X, drop_first=True)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

# ==============================
# Expected Loss Function
# ==============================
def expected_loss(input_data, loan_amount, recovery_rate=0.1):
    
    input_df = pd.DataFrame([input_data])
    input_df = pd.get_dummies(input_df)
    
    # Align columns
    input_df = input_df.reindex(columns=X.columns, fill_value=0)
    
    # Scale
    input_scaled = scaler.transform(input_df)
    
    # Predict PD
    pd_prob = model.predict_proba(input_scaled)[0][1]
    
    # Calculate Expected Loss
    LGD = 1 - recovery_rate
    EL = pd_prob * LGD * loan_amount
    
    return {
        "PD": pd_prob,
        "Expected Loss": EL
    }

# Example test
sample = X.iloc[0].to_dict()
result = expected_loss(sample, loan_amount=100000)

print(result)