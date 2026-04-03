import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score

# 1. Load Data

train_data = pd.read_csv('./Data/train.csv').to_numpy()
test_data  = pd.read_csv('./Data/test.csv').to_numpy()

X_train = train_data[:, 0:-1]
y_train = train_data[:, -1]

X_test  = test_data[:, 0:-1]
y_test  = test_data[:, -1]

# 2. Preprocessing — RobustScaler
# RobustScaler standardizes features using the median and interquartile range (IQR)
# instead of mean and standard deviation. This makes it more resistant to outliers,
# which are present in features like Ripeness and Weight.

scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# 3. Model Definitions — Best Hyperparameters (pre-tuned)

# --- Logistic Regression ---
# Best params: C=1.0, penalty='l2', solver='saga'
# Val accuracy: ~73.9% | CV accuracy: ~74.6%
lr_model = LogisticRegression(
    C=1.0,
    penalty='l2',
    solver='saga',
    max_iter=500,
    random_state=42
)

# --- Decision Tree ---
# Best params: criterion='gini', max_depth=None, min_samples_leaf=8, min_samples_split=2
# Val accuracy: ~78.9% | CV accuracy: ~82.9%
# min_samples_leaf=8
dt_model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=None,
    min_samples_leaf=8,
    min_samples_split=2,
    random_state=42
)

# --- SVM (Final Model) ---
# Best params: C=12.476, gamma=0.456, kernel='rbf'
# Val accuracy: ~89.8% | CV accuracy: ~90.7%
# The RBF kernel maps features into a high-dimensional space, capturing non-linear
# boundaries. C controls the margin width vs. misclassification tradeoff;
# gamma controls the influence radius of each training sample.
svm_model = SVC(
    C=12.476,
    gamma=0.456,
    kernel='rbf',
    random_state=42
)



# 4. Train All Three Models on Full Training Set
lr_model.fit(X_train_scaled, y_train)
dt_model.fit(X_train_scaled, y_train)
svm_model.fit(X_train_scaled, y_train)

# 5. Evaluate on Test Set
lr_acc  = accuracy_score(y_test, lr_model.predict(X_test_scaled))
dt_acc  = accuracy_score(y_test, dt_model.predict(X_test_scaled))
svm_acc = accuracy_score(y_test, svm_model.predict(X_test_scaled))

print(f"Logistic Regression Test Accuracy: {lr_acc * 100:.2f}%")
print(f"Decision Tree       Test Accuracy: {dt_acc * 100:.2f}%")
print(f"SVM                 Test Accuracy: {svm_acc * 100:.2f}%")

# Final output — best model (SVM)
print(f"\nTest Accuracy: {svm_acc * 100:.2f}%")
