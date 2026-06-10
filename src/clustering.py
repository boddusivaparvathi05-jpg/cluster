from sklearn.cluster import KMeans

def perform_clustering(data):
    model = KMeans(n_clusters=5, random_state=42)
    labels = model.fit_predict(data)
    return model, labels