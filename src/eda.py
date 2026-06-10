import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

def generate_eda_plots():
    df = pd.read_csv("data/Mall_Customers.csv")

    # Age Distribution
    plt.figure(figsize=(8,5))
    sns.histplot(df["Age"], bins=20)
    plt.title("Age Distribution")
    plt.savefig("age_distribution.png")
    plt.close()

    # Gender Distribution
    plt.figure(figsize=(6,4))
    sns.countplot(x="Gender", data=df)
    plt.title("Gender Distribution")
    plt.savefig("gender_distribution.png")
    plt.close()

    # Income Distribution
    plt.figure(figsize=(8,5))
    sns.histplot(df["Annual Income (k$)"], bins=20)
    plt.title("Income Distribution")
    plt.savefig("income_distribution.png")
    plt.close()

    # Spending Distribution
    plt.figure(figsize=(8,5))
    sns.histplot(df["Spending Score (1-100)"], bins=20)
    plt.title("Spending Distribution")
    plt.savefig("spending_distribution.png")
    plt.close()

    # Elbow Method
    X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

    wcss = []
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)

    plt.figure(figsize=(8,5))
    plt.plot(range(1,11), wcss, marker="o")
    plt.title("Elbow Method")
    plt.xlabel("Number of Clusters")
    plt.ylabel("WCSS")
    plt.savefig("elbow_method.png")
    plt.close()

    print("All plots generated successfully!")