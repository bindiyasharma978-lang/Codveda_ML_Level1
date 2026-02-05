import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset (space-separated, no header)
data = pd.read_csv("data.csv", sep=r"\s+", header=None)

# Column names for Boston Housing dataset
data.columns = [
    "CRIM", "ZN", "INDUS", "CHAS", "NOX",
    "RM", "AGE", "DIS", "RAD", "TAX",
    "PTRATIO", "B", "LSTAT", "MEDV"
]

print("Dataset loaded successfully")
print(data.head())
# Check missing values
print("\nMissing values in each column:")
print(data.isnull().sum())
# Separate features and target
X = data.drop("MEDV", axis=1)
y = data["MEDV"]

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)
# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nFeatures standardized successfully")
# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print("\nTrain-test split completed")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
