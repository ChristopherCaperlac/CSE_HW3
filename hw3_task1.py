from collections import Counter
import random
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
import time

# Distance functions implemented in pure python but they're too slow so unused.
def euclid_distance(point1, point2):
    squared_distance = 0
    for i in range(len(point1)):
        squared_distance += (point1[i] - point2[i]) ** 2
    return squared_distance ** 0.5

def cosine_similarity(point1, point2):
    return 1 - (np.dot(point1, point2) / (np.linalg.norm(point1) * np.linalg.norm(point2)))

def jaccard_similarity(point1, point2):
    set1 = set(point1)
    set2 = set(point2)
    return 1 - (len(set1.intersection(set2)) / len(set1.union(set2)))


def mean(points):
    mean_point = [0] * len(points[0])
    for i in range(len(points[0])):
        mean_point[i] = sum(point[i] for point in points) / len(points)
    return tuple(mean_point)

def kmeans(points, k, max_iterations=50, method='euclidean'):
    centroids = random.sample(points, k)

    # I'm using cdist instead of python because it's 10x faster and I don't want to waste time waiting for it to run on pure python. 
    # Initial Assignment
    dist_matrix = cdist(points, centroids, metric=method)
    labels = np.argmin(dist_matrix, axis=1)
        
    clusters = {centroid: [] for centroid in centroids}
    for i, label in enumerate(labels):
        clusters[centroids[label]].append(points[i])

    for i in range(max_iterations):
        # Update centroids by mean
        new_centroids = []
        for centroid, cluster_points in clusters.items():
            new_centroids.append(mean(cluster_points) if cluster_points else random.sample(points, 1)[0])
        
        # Assign points to nearest centroid
        dist_matrix = cdist(points, new_centroids, metric=method)
        new_labels = np.argmin(dist_matrix, axis=1)

        new_clusters = {new_centroid: [] for new_centroid in new_centroids}
        for j, new_label in enumerate(new_labels):
            new_clusters[new_centroids[new_label]].append(points[j])

        # Stopping Critera
        if centroids == new_centroids:
            print(f"Stopped after {i+1} iterations")
            break

        centroids = new_centroids
        clusters = new_clusters
        labels = new_labels
    
    return centroids, clusters

def sse(clusters):
    total = 0
    for centroid, points in clusters.items():
        if not points:
            continue
        total += np.sum((np.array(points) - centroid)) ** 2
    return total

def calculate_clusters_majority(clusters, labels_dict):
    clusters_majority = {}
    for centroid, points in clusters.items():
        labels_list = [labels_dict[point] for point in points]
        if not labels_list:
            clusters_majority[centroid] = None
            continue
        freq = Counter(labels_list)
        most_common = freq.most_common(1)[0][0]
        clusters_majority[centroid] = most_common
    return clusters_majority

def calculate_accuracy(clusters, labels_dict, clusters_majority):
    correct = 0
    total = 0
    for centroid, points in clusters.items():
        majority_label = clusters_majority[centroid]
        for point in points:
            if labels_dict[point] == majority_label:
                correct += 1
            total += 1
    return correct / total

def main():
    x_df = pd.read_csv('data.csv')
    y_df = pd.read_csv('label.csv')
    points = [tuple(row) for row in x_df.values]
    labels_dict = {tuple(row): y_df.iloc[i].values[0] for i, row in enumerate(x_df.values)}

    # points = [(1, 2, 3), (1, 4, 5), (1, 0, 2), (4, 2, 3), (4, 4, 5), (4, 0, 2)]
    start_time = time.time()
    centroids, clusters = kmeans(points, k=10, max_iterations=100, method='euclidean')
    end_time = time.time()
    print(f"Training took {end_time - start_time:.2f} seconds")
    print(f"SSE: {sse(clusters)}")

    clusters_majority = calculate_clusters_majority(clusters, labels_dict)
    accuracy = calculate_accuracy(clusters, labels_dict, clusters_majority)
    print(f"accuracy: {accuracy}")

if __name__ == "__main__":
    main()