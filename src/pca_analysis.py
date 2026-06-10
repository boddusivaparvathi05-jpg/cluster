from sklearn.decomposition import PCA

def apply_pca(data):
    pca = PCA(n_components=2)
    return pca.fit_transform(data)