import pandas as pd

data = pd.read_csv("data.csv", sep=r"\s+", header=None)

print(data.head())
print(data.info())
