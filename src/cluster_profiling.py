def profile_clusters(df, labels):

    df['Cluster'] = labels

    print("\nCluster Summary\n")

    print(
        df.groupby('Cluster')[
            ['Age',
             'Annual Income (k$)',
             'Spending Score (1-100)']
        ].mean()
    )

    return df