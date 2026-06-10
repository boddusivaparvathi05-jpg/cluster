import joblib
from pathlib import Path

from src.data_preprocessing import preprocess_data
from src.clustering import perform_clustering
from src.pca_analysis import apply_pca
from src.visualization import plot_clusters

base_dir = Path(__file__).resolve().parent
csv_path = base_dir / "data" / "mall_customers.csv"

if not csv_path.exists():
    raise FileNotFoundError(f"Dataset not found: {csv_path}")


df, scaled_data = preprocess_data(str(csv_path))

model, labels = perform_clustering(scaled_data)

df["Cluster"] = labels

pca_data = apply_pca(scaled_data)

plot_clusters(pca_data, labels)

joblib.dump(model, base_dir / "models" / "kmeans_model.pkl")

print("Project Executed Successfully")