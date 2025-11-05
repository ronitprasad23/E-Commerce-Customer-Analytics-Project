import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def perform_kmeans_clustering(rfm, n_clusters = 4):
    """
    Perform K-Means clustering on RFM scores

    perameters:
    rfm (pd.DataFrame): RFM dataframe with scores n_clusters (int): Number of clusters

    Returns:
    tuple: (rfm dataframe with clusters, kmeans model)
    """

    # Extract RFM scores for clustering

    X = rfm[['R_Score', 'F_Score', 'M_Score']].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, n_init = 10, random_state=42)

    rfm['Cluster'] = kmeans.fit_predict(X_scaled)

    return rfm, kmeans

def get_cluster_summary(rfm):
    """
    Get summary statistics for each cluster
    """

    cluster_summary = rfm.groupby('Cluster').agg({
        'R_Score': 'mean',
        'F_Score': 'mean',
        'M_Score': 'mean',
        'Recency': 'mean',
        'Frequency': 'mean',
        'MonetaryValue': 'mean'
    }).round(2).reset_index()

    # Add Cluster Size

    cluster_size = rfm.groupby('Cluster').size().reset_index(name = 'CustomerCount')

    cluster_summary = pd.merge(cluster_summary, cluster_size, on='Cluster')

    return cluster_summary

def assign_cluster_names(cluster_id, cluster_summary):
    """
    Assign description names to cluster based on characteristics
    """

    # Find the row for this cluster

    row = cluster_summary[cluster_summary['Cluster'] == cluster_id].iloc[0]

    if row['F_Score'] >= 4 and row['M_Score'] >= 4:
        return 'Champion'
    elif row['R_Score'] >= 4 and row['F_Score'] >= 3:
        return 'Loyal Customers'
    elif row['R_Score'] >= 4 and row['F_Score'] < 3:
        return 'Potential Loyalists'
    elif row['R_Score'] < 3 and row['F_Score'] >= 3:
        return 'At Risk'
    else:
        return 'Hibernating'
    
def find_optimal_clusters(rfm, max_clusters = 10):
    """
    Find optimal number of cluster using elbow method

    parameters:
    rfm (pd.DataFrame): RFM dataframe with scores max_clusters (int): Maxinum number of clusters to test

    Returns:
    list: Inertia values for each k
    """

    X = rfm[['R_Score', 'F_Score', 'M_Score']].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    inertia = []

    for k in range(2, max_clusters + 1):
        kmeans = KMeans(n_clusters=k, n_init = 10, random_state = 42)
        kmeans.fit(X_scaled)
        inertia.append(kmeans.inertia_)

    return inertia