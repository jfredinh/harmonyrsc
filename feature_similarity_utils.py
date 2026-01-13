"""
Utility functions for assessing feature similarity pre and post normalization.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Optional


def calculate_feature_correlations(
    pre_features: np.ndarray,
    post_features: np.ndarray,
    feature_names: np.ndarray
) -> pd.DataFrame:
    """
    Calculate feature-wise Pearson correlation between pre and post normalization features.

    Parameters
    ----------
    pre_features : np.ndarray
        Original features matrix of shape (n_samples, n_features).
    post_features : np.ndarray
        Transformed features matrix of shape (n_samples, n_features).
    feature_names : np.ndarray
        Array of feature column names.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: feature_index, feature, correlation,
        pre_harmony_mean, post_harmony_mean. Sorted by correlation descending.
    """
    n_features = pre_features.shape[1]
    correlations = np.zeros(n_features)
    pre_means = np.zeros(n_features)
    post_means = np.zeros(n_features)

    for i in range(n_features):
        pre_col = pre_features[:, i]
        post_col = post_features[:, i]

        if np.std(pre_col) > 0 and np.std(post_col) > 0:
            correlations[i] = np.corrcoef(pre_col, post_col)[0, 1]
        else:
            correlations[i] = np.nan

        pre_means[i] = np.mean(pre_col)
        post_means[i] = np.mean(post_col)

    correlation_df = pd.DataFrame({
        'feature_index': np.arange(n_features),
        'feature': feature_names,
        'correlation': correlations,
        'pre_harmony_mean': pre_means,
        'post_harmony_mean': post_means
    })

    correlation_df = correlation_df.sort_values('correlation', ascending=False).reset_index(drop=True)
    return correlation_df


def get_feature_groups(feature_name: str) -> Tuple[str, str]:
    """
    Extract first two components from underscore-separated feature names.

    Parameters
    ----------
    feature_name : str
        Feature name with underscore-separated components.

    Returns
    -------
    Tuple[str, str]
        Tuple of (group1, group2) extracted from feature name.
    """
    parts = feature_name.split('_')
    if len(parts) >= 2:
        return parts[0], parts[1]
    elif len(parts) == 1:
        return parts[0], 'Other'
    else:
        return 'Unknown', 'Unknown'


def add_feature_groups(correlation_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add group columns to correlation DataFrame based on feature names.

    Parameters
    ----------
    correlation_df : pd.DataFrame
        DataFrame with 'feature' column.

    Returns
    -------
    pd.DataFrame
        DataFrame with added 'group1' and 'group2' columns.
    """
    df = correlation_df.copy()
    df['group1'], df['group2'] = zip(*df['feature'].apply(get_feature_groups))
    return df


def create_correlation_heatmap(
    correlation_df: pd.DataFrame,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 10),
    dpi: int = 150,
    title: str = 'Average Pre/Post Harmony Correlation by Feature Group'
) -> plt.Figure:
    """
    Create heatmap of average correlation grouped by feature name components.

    Parameters
    ----------
    correlation_df : pd.DataFrame
        DataFrame with 'feature' and 'correlation' columns.
    output_path : str, optional
        Path to save the heatmap image. If None, figure is not saved.
    figsize : Tuple[int, int]
        Figure size.
    dpi : int
        DPI for saved image.
    title : str
        Title for the heatmap.

    Returns
    -------
    plt.Figure
        The matplotlib figure object.
    """
    df = add_feature_groups(correlation_df)

    heatmap_data = df.groupby(['group1', 'group2'])['correlation'].mean().unstack(fill_value=np.nan)

    fig = plt.figure(figsize=figsize)
    vmin = np.nanmin(heatmap_data.values)
    vmax = np.nanmax(heatmap_data.values)
    center = (vmin + vmax) / 2
    sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='RdYlGn', center=center,
                vmin=vmin, vmax=vmax, cbar_kws={'label': 'Mean Correlation'})
    plt.title(title)
    plt.xlabel('Group 2 (Second component)')
    plt.ylabel('Group 1 (First component)')
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=dpi)
        print(f"Saved correlation heatmap to: {output_path}")

    return fig


def calculate_grouped_correlations(correlation_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate grouped correlation statistics by feature name components.

    Parameters
    ----------
    correlation_df : pd.DataFrame
        DataFrame with 'feature' and 'correlation' columns.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: group1, group2, mean_correlation,
        std_correlation, feature_count. Sorted by mean_correlation descending.
    """
    df = add_feature_groups(correlation_df)

    grouped_corr_df = df.groupby(['group1', 'group2']).agg({
        'correlation': ['mean', 'std', 'count']
    }).reset_index()
    grouped_corr_df.columns = ['group1', 'group2', 'mean_correlation', 'std_correlation', 'feature_count']
    grouped_corr_df = grouped_corr_df.sort_values('mean_correlation', ascending=False)

    return grouped_corr_df


def calculate_pca_feature_importance(
    pca_components: np.ndarray,
    explained_variance_ratio: np.ndarray,
    feature_names: np.ndarray,
    include_loadings: bool = True
) -> pd.DataFrame:
    """
    Calculate PCA feature importance as weighted sum of squared loadings.

    Parameters
    ----------
    pca_components : np.ndarray
        PCA loadings matrix of shape (n_features, n_components).
    explained_variance_ratio : np.ndarray
        Explained variance ratio for each PC.
    feature_names : np.ndarray
        Array of feature column names.
    include_loadings : bool
        Whether to include individual PC loadings in output.

    Returns
    -------
    pd.DataFrame
        DataFrame with feature importance scores, sorted descending.
    """
    feature_importance = np.sum(pca_components**2 * explained_variance_ratio, axis=1)

    pca_importance_df = pd.DataFrame({
        'feature_index': np.arange(len(feature_names)),
        'feature': feature_names,
        'importance': feature_importance,
    })

    if include_loadings:
        for i in range(pca_components.shape[1]):
            pca_importance_df[f'PC{i+1}_loading'] = pca_components[:, i]

    pca_importance_df = pca_importance_df.sort_values('importance', ascending=False).reset_index(drop=True)

    return pca_importance_df


def create_pca_variance_df(explained_variance_ratio: np.ndarray) -> pd.DataFrame:
    """
    Create DataFrame with PCA explained variance information.

    Parameters
    ----------
    explained_variance_ratio : np.ndarray
        Explained variance ratio for each PC.

    Returns
    -------
    pd.DataFrame
        DataFrame with PC names, explained variance ratios, and cumulative ratios.
    """
    variance_df = pd.DataFrame({
        'PC': [f'PC{i+1}' for i in range(len(explained_variance_ratio))],
        'explained_variance_ratio': explained_variance_ratio,
        'cumulative_variance_ratio': np.cumsum(explained_variance_ratio)
    })
    return variance_df


def print_correlation_stats(correlations: np.ndarray) -> None:
    """
    Print summary statistics for correlations.

    Parameters
    ----------
    correlations : np.ndarray
        Array of correlation values (may contain NaN).
    """
    valid_corr = correlations[~np.isnan(correlations)]
    print(f"Correlation stats - Mean: {valid_corr.mean():.4f}, "
          f"Min: {valid_corr.min():.4f}, "
          f"Max: {valid_corr.max():.4f}")


def assess_feature_similarity(
    pre_features: np.ndarray,
    post_features: np.ndarray,
    feature_names: np.ndarray,
    output_base_path: str,
    pca_components: Optional[np.ndarray] = None,
    explained_variance_ratio: Optional[np.ndarray] = None,
    close_figures: bool = True
) -> dict:
    """
    Complete feature similarity assessment pipeline.

    Calculates correlations, creates heatmap, saves grouped statistics,
    and optionally saves PCA importance.

    Parameters
    ----------
    pre_features : np.ndarray
        Original features matrix.
    post_features : np.ndarray
        Transformed features matrix.
    feature_names : np.ndarray
        Array of feature column names.
    output_base_path : str
        Base path for output files (without extension).
    pca_components : np.ndarray, optional
        PCA loadings matrix. If provided with explained_variance_ratio,
        PCA importance will be calculated.
    explained_variance_ratio : np.ndarray, optional
        Explained variance ratio for each PC.
    close_figures : bool
        Whether to close matplotlib figures after saving.

    Returns
    -------
    dict
        Dictionary containing:
        - 'correlation_df': Feature correlations DataFrame
        - 'grouped_df': Grouped correlations DataFrame
        - 'pca_importance_df': PCA importance DataFrame (if PCA data provided)
        - 'variance_df': PCA variance DataFrame (if PCA data provided)
    """
    results = {}

    print("Calculating feature correlations...")
    correlation_df = calculate_feature_correlations(pre_features, post_features, feature_names)
    results['correlation_df'] = correlation_df

    correlation_output_path = f"{output_base_path}_feature_correlations.csv"
    correlation_df.to_csv(correlation_output_path, index=False)
    print(f"Saved feature correlations to: {correlation_output_path}")

    print_correlation_stats(correlation_df['correlation'].values)

    heatmap_output_path = f"{output_base_path}_correlation_heatmap.png"
    fig = create_correlation_heatmap(correlation_df, output_path=heatmap_output_path)
    if close_figures:
        plt.close(fig)

    grouped_df = calculate_grouped_correlations(correlation_df)
    results['grouped_df'] = grouped_df

    grouped_output_path = f"{output_base_path}_grouped_correlations.csv"
    grouped_df.to_csv(grouped_output_path, index=False)
    print(f"Saved grouped correlations to: {grouped_output_path}")

    if pca_components is not None and explained_variance_ratio is not None:
        print("Saving PCA feature importance...")

        pca_importance_df = calculate_pca_feature_importance(
            pca_components, explained_variance_ratio, feature_names
        )
        results['pca_importance_df'] = pca_importance_df

        pca_importance_output_path = f"{output_base_path}_pca_feature_importance.csv"
        pca_importance_df.to_csv(pca_importance_output_path, index=False)
        print(f"Saved PCA feature importance to: {pca_importance_output_path}")

        variance_df = create_pca_variance_df(explained_variance_ratio)
        results['variance_df'] = variance_df

        variance_output_path = f"{output_base_path}_pca_explained_variance.csv"
        variance_df.to_csv(variance_output_path, index=False)
        print(f"Saved PCA explained variance to: {variance_output_path}")

    return results


def calculate_kbet(
    features: np.ndarray,
    batch_labels: np.ndarray,
    k: int = 50,
    alpha: float = 0.05,
    n_samples: Optional[int] = None,
    random_state: int = 42
) -> dict:
    """
    Calculate kBET (k-nearest neighbor Batch Effect Test) score.

    kBET tests whether the local neighborhood batch composition matches
    the global batch distribution. Lower rejection rate = better batch mixing.

    Parameters
    ----------
    features : np.ndarray
        Feature matrix of shape (n_samples, n_features).
    batch_labels : np.ndarray
        Batch labels for each sample.
    k : int
        Number of nearest neighbors to consider.
    alpha : float
        Significance level for chi-squared test.
    n_samples : int, optional
        Number of samples to test (for speed). If None, tests all samples.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        Dictionary with keys:
        - 'rejection_rate': Proportion of cells rejecting null hypothesis (0-1)
        - 'mean_chi2': Mean chi-squared statistic
        - 'acceptance_rate': 1 - rejection_rate (for convenience)
    """
    from scipy.spatial import cKDTree
    from scipy.stats import chi2

    np.random.seed(random_state)

    n_total = features.shape[0]

    # Handle NaN values
    features_clean = np.nan_to_num(features, nan=0.0)

    # Subsample if requested
    if n_samples is not None and n_samples < n_total:
        sample_idx = np.random.choice(n_total, n_samples, replace=False)
    else:
        sample_idx = np.arange(n_total)

    # Build KD-tree for nearest neighbor search
    tree = cKDTree(features_clean)

    # Get global batch frequencies
    unique_batches, batch_counts = np.unique(batch_labels, return_counts=True)
    global_freq = batch_counts / n_total
    n_batches = len(unique_batches)

    # Degrees of freedom for chi-squared test
    df = n_batches - 1

    rejections = 0
    chi2_stats = []

    for idx in sample_idx:
        # Find k nearest neighbors (excluding self)
        _, neighbor_idx = tree.query(features_clean[idx], k=k+1)
        neighbor_idx = neighbor_idx[1:]  # Exclude self

        # Get batch labels of neighbors
        neighbor_batches = batch_labels[neighbor_idx]

        # Count batch frequencies in neighborhood
        local_counts = np.zeros(n_batches)
        for i, batch in enumerate(unique_batches):
            local_counts[i] = np.sum(neighbor_batches == batch)

        # Expected counts based on global frequency
        expected_counts = global_freq * k

        # Avoid division by zero
        expected_counts = np.maximum(expected_counts, 1e-10)

        # Chi-squared statistic
        chi2_stat = np.sum((local_counts - expected_counts) ** 2 / expected_counts)
        chi2_stats.append(chi2_stat)

        # Test against chi-squared distribution
        p_value = 1 - chi2.cdf(chi2_stat, df)
        if p_value < alpha:
            rejections += 1

    rejection_rate = rejections / len(sample_idx)

    return {
        'rejection_rate': rejection_rate,
        'acceptance_rate': 1 - rejection_rate,
        'mean_chi2': np.mean(chi2_stats),
        'n_tested': len(sample_idx)
    }


def compute_umap_embedding(
    features: np.ndarray,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    n_components: int = 2,
    metric: str = 'euclidean',
    random_state: int = 42
) -> np.ndarray:
    """
    Compute UMAP embedding for feature matrix.

    Parameters
    ----------
    features : np.ndarray
        Feature matrix of shape (n_samples, n_features).
    n_neighbors : int
        Number of neighbors for UMAP.
    min_dist : float
        Minimum distance parameter for UMAP.
    n_components : int
        Number of UMAP dimensions.
    metric : str
        Distance metric for UMAP.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        UMAP embedding of shape (n_samples, n_components).
    """
    try:
        from cuml.manifold import UMAP
        print("Using GPU-accelerated UMAP (cuML)")
        reducer = UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            n_components=n_components,
            metric=metric,
            random_state=random_state
        )
    except ImportError:
        from umap import UMAP
        print("Using CPU UMAP (umap-learn)")
        reducer = UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            n_components=n_components,
            metric=metric,
            random_state=random_state
        )

    embedding = reducer.fit_transform(features)
    return embedding


def plot_umap_single(
    embedding: np.ndarray,
    color_labels: np.ndarray,
    ax: Optional[plt.Axes] = None,
    title: str = 'UMAP',
    point_size: float = 1,
    alpha: float = 0.5,
    legend: bool = True,
    legend_loc: str = 'best'
) -> plt.Axes:
    """
    Create a single UMAP scatter plot colored by labels.

    Parameters
    ----------
    embedding : np.ndarray
        UMAP coordinates of shape (n_samples, 2).
    color_labels : np.ndarray
        Labels for coloring points.
    ax : plt.Axes, optional
        Matplotlib axes to plot on. If None, creates new figure.
    title : str
        Plot title.
    point_size : float
        Size of scatter points.
    alpha : float
        Transparency of points.
    legend : bool
        Whether to show legend.
    legend_loc : str
        Legend location.

    Returns
    -------
    plt.Axes
        The matplotlib axes object.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))

    unique_labels = np.unique(color_labels)
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))

    for i, label in enumerate(unique_labels):
        mask = color_labels == label
        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            c=[colors[i]],
            label=label,
            s=point_size,
            alpha=alpha
        )

    ax.set_xlabel('UMAP1')
    ax.set_ylabel('UMAP2')
    ax.set_title(title)

    if legend and len(unique_labels) <= 20:
        ax.legend(loc=legend_loc, markerscale=3, fontsize=8)

    return ax


def create_umap_comparison_plot(
    data_stages: dict,
    color_labels: np.ndarray,
    output_path: Optional[str] = None,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    point_size: float = 1,
    alpha: float = 0.5,
    figsize: Tuple[int, int] = (16, 12),
    dpi: int = 150,
    suptitle: str = 'UMAP Comparison Across Processing Stages',
    compute_kbet: bool = True,
    kbet_k: int = 50,
    kbet_n_samples: Optional[int] = 5000
) -> Tuple[plt.Figure, dict, Optional[dict]]:
    """
    Create multi-panel UMAP comparison plot for different processing stages.

    Parameters
    ----------
    data_stages : dict
        Dictionary mapping stage names to feature matrices.
        Example: {'Pre-PCA': features, 'Post-PCA': pca_coords, ...}
    color_labels : np.ndarray
        Labels for coloring points (e.g., batch/source metadata).
    output_path : str, optional
        Path to save the figure. If None, figure is not saved.
    n_neighbors : int
        Number of neighbors for UMAP.
    min_dist : float
        Minimum distance parameter for UMAP.
    point_size : float
        Size of scatter points.
    alpha : float
        Transparency of points.
    figsize : Tuple[int, int]
        Figure size.
    dpi : int
        DPI for saved image.
    suptitle : str
        Super title for the figure.
    compute_kbet : bool
        Whether to compute kBET scores and add to titles.
    kbet_k : int
        Number of neighbors for kBET calculation.
    kbet_n_samples : int, optional
        Number of samples for kBET (for speed). None tests all.

    Returns
    -------
    Tuple[plt.Figure, dict, Optional[dict]]
        Tuple of (figure, embeddings_dict, kbet_results_dict).
    """
    n_stages = len(data_stages)
    n_cols = min(2, n_stages)
    n_rows = (n_stages + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_stages == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    embeddings = {}
    kbet_results = {} if compute_kbet else None

    for i, (stage_name, features) in enumerate(data_stages.items()):
        print(f"Computing UMAP for {stage_name}...")

        # Handle NaN values
        features_clean = np.nan_to_num(features, nan=0.0)

        embedding = compute_umap_embedding(
            features_clean,
            n_neighbors=n_neighbors,
            min_dist=min_dist
        )
        embeddings[stage_name] = embedding

        # Calculate kBET if requested
        title = stage_name
        if compute_kbet:
            print(f"Computing kBET for {stage_name}...")
            kbet = calculate_kbet(
                features_clean,
                color_labels,
                k=kbet_k,
                n_samples=kbet_n_samples
            )
            kbet_results[stage_name] = kbet
            rejection_pct = kbet['rejection_rate'] * 100
            title = f"{stage_name}\nkBET rejection: {rejection_pct:.1f}%"
            print(f"  kBET rejection rate: {rejection_pct:.1f}%")

        plot_umap_single(
            embedding,
            color_labels,
            ax=axes[i],
            title=title,
            point_size=point_size,
            alpha=alpha,
            legend=(i == 0)  # Only show legend on first plot
        )

    # Hide unused axes
    for j in range(n_stages, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(suptitle, fontsize=14, fontweight='bold')
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
        print(f"Saved UMAP comparison plot to: {output_path}")

    return fig, embeddings, kbet_results


def visualize_harmony_stages(
    original_features: np.ndarray,
    pca_features: np.ndarray,
    harmony_pca_features: np.ndarray,
    reconstructed_features: np.ndarray,
    color_labels: np.ndarray,
    output_path: Optional[str] = None,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    point_size: float = 1,
    alpha: float = 0.5,
    figsize: Tuple[int, int] = (16, 12),
    dpi: int = 150,
    close_figure: bool = True,
    compute_kbet: bool = True,
    kbet_k: int = 50,
    kbet_n_samples: Optional[int] = 5000
) -> Tuple[plt.Figure, dict, Optional[dict]]:
    """
    Visualize feature space with UMAP across all Harmony processing stages.

    Creates a 2x2 panel showing:
    - Pre-PCA (original features)
    - Post-PCA (PCA coordinates)
    - Post-Harmony (harmonized PCA coordinates)
    - Post-Harmony Reconstruction (reconstructed features)

    Each panel title includes kBET rejection rate to quantify batch effects.

    Parameters
    ----------
    original_features : np.ndarray
        Original feature matrix before PCA.
    pca_features : np.ndarray
        PCA-transformed features.
    harmony_pca_features : np.ndarray
        Harmony-corrected PCA features.
    reconstructed_features : np.ndarray
        Reconstructed features from harmonized PCA.
    color_labels : np.ndarray
        Labels for coloring points (e.g., Metadata_Source).
    output_path : str, optional
        Path to save the figure.
    n_neighbors : int
        Number of neighbors for UMAP.
    min_dist : float
        Minimum distance parameter for UMAP.
    point_size : float
        Size of scatter points.
    alpha : float
        Transparency of points.
    figsize : Tuple[int, int]
        Figure size.
    dpi : int
        DPI for saved image.
    close_figure : bool
        Whether to close the figure after saving.
    compute_kbet : bool
        Whether to compute kBET batch effect scores.
    kbet_k : int
        Number of neighbors for kBET calculation.
    kbet_n_samples : int, optional
        Number of samples for kBET (for speed). None tests all.

    Returns
    -------
    Tuple[plt.Figure, dict, Optional[dict]]
        Tuple of (figure, embeddings_dict, kbet_results_dict).
    """
    data_stages = {
        'Pre-PCA (Original Features)': original_features,
        'Post-PCA': pca_features,
        'Post-Harmony (PCA space)': harmony_pca_features,
        'Post-Harmony Reconstruction': reconstructed_features
    }

    fig, embeddings, kbet_results = create_umap_comparison_plot(
        data_stages=data_stages,
        color_labels=color_labels,
        output_path=output_path,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        point_size=point_size,
        alpha=alpha,
        figsize=figsize,
        dpi=dpi,
        suptitle='UMAP Visualization by Metadata Source Across Processing Stages',
        compute_kbet=compute_kbet,
        kbet_k=kbet_k,
        kbet_n_samples=kbet_n_samples
    )

    if close_figure and output_path:
        plt.close(fig)

    return fig, embeddings, kbet_results
