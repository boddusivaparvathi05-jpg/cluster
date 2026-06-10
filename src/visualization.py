import matplotlib.pyplot as plt

def plot_clusters(data, labels):
    plt.figure(figsize=(8,6))
    plt.scatter(data[:,0], data[:,1], c=labels)
    plt.title("Customer Segmentation")
    plt.show()