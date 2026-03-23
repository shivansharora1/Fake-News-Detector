import pandas as pd

# Load datasets
true = pd.read_csv("True.csv")
fake = pd.read_csv("Fake.csv")

# Add labels: Real = 1, Fake = 0
true["label"] = 1
fake["label"] = 0

# Combine
df = pd.concat([true, fake], ignore_index=True)

# Keep only required columns
df = df[["text", "label"]].dropna()

# Save
df.to_csv("data/fake_or_real_news.csv", index=False)

print("✅ Dataset prepared: data/fake_or_real_news.csv")
print(df.head())
