import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("=== Task 1: Loading and Exploring Dataset ===")

try:
    df = sns.load_dataset('iris')
    print("\nFirst five rows of the dataset:")
    print(df.head())
    print("\nDataset Information:")
    print(df.info())
    print("\nMissing values in each column:")
    print(df.isnull().sum())
    df = df.dropna()
    print("\nDataset after cleaning:")
    print(df.info())

except FileNotFoundError:
    print("Error: The dataset file was not found.")
except Exception as e:
    print("An error occurred while loading the dataset:", e)

print("\n=== Task 2: Basic Data Analysis ===")
print("\nDescriptive Statistics:")
print(df.describe())

print("\nAverage measurements per species:")
grouped_data = df.groupby('species').mean(numeric_only=True)
print(grouped_data)

print("\nInteresting Findings:")
print("- Setosa flowers generally have smaller petal lengths and widths.")
print("- Virginica species have the largest average petal size.")
print("- There’s a clear distinction in measurements among the three species.")

print("\n=== Task 3: Data Visualization ===")

plt.figure(figsize=(8, 5))
plt.plot(grouped_data.index, grouped_data['petal_length'], marker='o', color='green')
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 5))
sns.barplot(x=grouped_data.index, y=grouped_data['sepal_width'], palette="viridis")
plt.title("Average Sepal Width per Species")
plt.xlabel("Species")
plt.ylabel("Sepal Width (cm)")
plt.show()

plt.figure(figsize=(8, 5))
plt.hist(df['sepal_length'], bins=15, color='skyblue', edgecolor='black')
plt.title("Distribution of Sepal Lengths")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x='sepal_length', y='petal_length', hue='species', palette='Set2')
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title='Species')
plt.show()

print("\nVisualizations completed successfully!")

print("\n=== Summary of Findings ===")
print("""
1. The dataset contains 150 samples of three Iris flower species.
2. Setosa species generally have the smallest petal dimensions, while Virginica has the largest.
3. The relationship between sepal length and petal length is strongly positive.
4. The distributions indicate distinct clusters, showing potential for classification models.
""")
