import pandas as pd
import numpy as np


df = pd.read_csv("data/creditcard.csv")

print("\n========== DATASET OVERVIEW ==========")
print("Dataset shape:", df.shape)

print("\n========== FIRST 5 TRANSACTIONS ==========")
print(df.head())

print("\n========== COLUMN INFORMATION ==========")
print(df.info())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum().sum())

print("\n========== FRAUD DISTRIBUTION ==========")
print(df["Class"].value_counts())

print("\n========== FRAUD PERCENTAGE ==========")
print(df["Class"].value_counts(normalize=True) * 100)

print("\n========== FEATURE STATISTICS ==========")
print(df.describe())

print("\n========== TIME INFORMATION ==========")
print("Minimum time:", df["Time"].min())
print("Maximum time:", df["Time"].max())
print("Already sorted by time:", df["Time"].is_monotonic_increasing)