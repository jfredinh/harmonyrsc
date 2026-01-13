import sys
import numpy as np
import pandas as pd
import anndata
import rapids_singlecell as rsc

# Load command line arguments
input_path = sys.argv[1] if len(sys.argv) > 1 else "../jump-profiling-recipe/outputs/compound_DL_CPCNN_no_source7_gpu_public/profiles_dropna_var_mad_int_featselect.parquet"
output_path = sys.argv[2] if len(sys.argv) > 2 else "../jump-profiling-recipe/outputs/compound_DL_CPCNN_no_source7_gpu/profiles_dropna_var_mad_int_featselect_harmonyrsc.parquet"
batch_key = sys.argv[3] if len(sys.argv) > 3 else "Metadata_Source"
n_clusters = int(sys.argv[4]) if len(sys.argv) > 4 else 300
n_pca = int(sys.argv[5]) if len(sys.argv) > 5 else 300

print(f"Parameters: n_clusters={n_clusters}, n_pca={n_pca}, batch_key={batch_key}")

df = pd.read_parquet(input_path)

# Split features and metadata
meta = df[[c for c in df.columns if c.startswith("Metadata_")]].copy()
# Convert string columns to categorical
for col in meta.columns:
    if meta[col].dtype == 'object':
        meta[col] = meta[col].astype('category')

# Create meaningful index from Source, Plate, and Well columns
meta.index = (meta['Metadata_Source'].astype(str) + ':' +
              meta['Metadata_Plate'].astype(str) + ':' +
              meta['Metadata_Well'].astype(str))

feats = df[[c for c in df.columns if not c.startswith("Metadata_")]].values

# Handle NaN values
feats = np.nan_to_num(feats, nan=0.0)

# Create AnnData with explicit string index
adata = anndata.AnnData(X=feats, obs=meta)

print(f"Original shape: {adata.shape}")

# Run PCA first
rsc.tl.pca(adata, n_comps=n_pca)
print(f"PCA complete: {adata.obsm['X_pca'].shape}")


# Run harmony on PCA coordinates (use GEMM to avoid CUDA alignment issues)
rsc.pp.harmony_integrate(adata, key=batch_key, use_gemm=True, n_clusters=n_clusters, max_iter_harmony=20)

print(f"Harmony complete: {adata.obsm['X_pca_harmony'].shape}")

# Save harmonized PCA data to parquet
# Create DataFrame with harmonized PCA features
harmony_features = adata.obsm['X_pca_harmony']
harmony_cols = [f"harmony_{i+1}" for i in range(harmony_features.shape[1])]
harmony_pca_df = pd.DataFrame(harmony_features, columns=harmony_cols, index=adata.obs.index)

# Add original metadata columns
for col in adata.obs.columns:
    harmony_pca_df[col] = adata.obs[col].values

# Save PCA harmonized data to parquet
harmony_pca_df.to_parquet(output_path)
print(f"Saved harmonized PCA data to: {output_path}")

# Inverse PCA: transform harmonized PCA coordinates back to original feature space
# Get the PCA components (loadings) - shape: (n_features, n_components)
pca_components = adata.varm['PCs']

# Inverse transform: multiply by transpose of loadings
reconstructed_features = harmony_features @ pca_components.T

# If PCA was zero-centered, add back the mean
if 'mean' in adata.uns['pca']:
    reconstructed_features = reconstructed_features + adata.uns['pca']['mean']

print(f"Reconstructed features shape: {reconstructed_features.shape}")

# Save reconstructed data back to parquet with original feature column names
original_feature_cols = [c for c in df.columns if not c.startswith("Metadata_")]
reconstructed_df = pd.DataFrame(reconstructed_features, columns=original_feature_cols, index=adata.obs.index)

# Add original metadata columns
for col in adata.obs.columns:
    reconstructed_df[col] = adata.obs[col].values

# Generate output path for reconstructed features
reconstructed_output_path = output_path.replace('.parquet', '_reconstructed.parquet')
reconstructed_df.to_parquet(reconstructed_output_path)
print(f"Saved reconstructed features to: {reconstructed_output_path}")

# Calculate feature-wise correlation between pre and post harmony
# Original features are in 'feats', reconstructed (post-harmony) are in 'reconstructed_features'
print("Calculating feature correlations...")

n_features = feats.shape[1]
correlations = np.zeros(n_features)
pre_means = np.zeros(n_features)
post_means = np.zeros(n_features)

for i in range(n_features):
    pre_col = feats[:, i]
    post_col = reconstructed_features[:, i]

    # Calculate Pearson correlation
    # Handle edge case where std is 0
    if np.std(pre_col) > 0 and np.std(post_col) > 0:
        correlations[i] = np.corrcoef(pre_col, post_col)[0, 1]
    else:
        correlations[i] = np.nan

    pre_means[i] = np.mean(pre_col)
    post_means[i] = np.mean(post_col)

# Create correlation summary DataFrame with original feature index
correlation_df = pd.DataFrame({
    'feature_index': np.arange(n_features),
    'feature': original_feature_cols,
    'correlation': correlations,
    'pre_harmony_mean': pre_means,
    'post_harmony_mean': post_means
})

# Rank by correlation (descending, highest correlation first)
correlation_df = correlation_df.sort_values('correlation', ascending=False).reset_index(drop=True)

# Save correlation summary to CSV
correlation_output_path = output_path.replace('.parquet', '_feature_correlations.csv')
correlation_df.to_csv(correlation_output_path, index=False)
print(f"Saved feature correlations to: {correlation_output_path}")
print(f"Correlation stats - Mean: {correlations[~np.isnan(correlations)].mean():.4f}, "
      f"Min: {correlations[~np.isnan(correlations)].min():.4f}, "
      f"Max: {correlations[~np.isnan(correlations)].max():.4f}")

# Create heatmap of average correlation grouped by feature name components
# Split feature names on "_" and group by first two components
import matplotlib.pyplot as plt
import seaborn as sns

# Extract first two components from feature names
def get_feature_groups(feature_name):
    parts = feature_name.split('_')
    if len(parts) >= 2:
        return parts[0], parts[1]
    elif len(parts) == 1:
        return parts[0], 'Other'
    else:
        return 'Unknown', 'Unknown'

correlation_df['group1'], correlation_df['group2'] = zip(*correlation_df['feature'].apply(get_feature_groups))

# Calculate mean correlation for each group combination
heatmap_data = correlation_df.groupby(['group1', 'group2'])['correlation'].mean().unstack(fill_value=np.nan)

# Create heatmap with data-adaptive color range
plt.figure(figsize=(12, 10))
vmin = np.nanmin(heatmap_data.values)
vmax = np.nanmax(heatmap_data.values)
center = (vmin + vmax) / 2
sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='RdYlGn', center=center,
            vmin=vmin, vmax=vmax, cbar_kws={'label': 'Mean Correlation'})
plt.title('Average Pre/Post Harmony Correlation by Feature Group')
plt.xlabel('Group 2 (Second component)')
plt.ylabel('Group 1 (First component)')
plt.tight_layout()

# Save heatmap
heatmap_output_path = output_path.replace('.parquet', '_correlation_heatmap.png')
plt.savefig(heatmap_output_path, dpi=150)
plt.close()
print(f"Saved correlation heatmap to: {heatmap_output_path}")

# Also save the grouped correlation data as CSV
grouped_corr_df = correlation_df.groupby(['group1', 'group2']).agg({
    'correlation': ['mean', 'std', 'count']
}).reset_index()
grouped_corr_df.columns = ['group1', 'group2', 'mean_correlation', 'std_correlation', 'feature_count']
grouped_corr_df = grouped_corr_df.sort_values('mean_correlation', ascending=False)

grouped_output_path = output_path.replace('.parquet', '_grouped_correlations.csv')
grouped_corr_df.to_csv(grouped_output_path, index=False)
print(f"Saved grouped correlations to: {grouped_output_path}")

# Save PCA feature importance (loadings and explained variance)
print("Saving PCA feature importance...")

pca_components = adata.varm['PCs']  # shape: (n_features, n_components)
explained_variance_ratio = adata.uns['pca']['variance_ratio']

# Calculate feature importance as sum of squared loadings weighted by explained variance
# This gives higher weight to features that contribute more to high-variance PCs
feature_importance = np.sum(pca_components**2 * explained_variance_ratio, axis=1)

# Create PCA importance DataFrame
pca_importance_df = pd.DataFrame({
    'feature_index': np.arange(len(original_feature_cols)),
    'feature': original_feature_cols,
    'importance': feature_importance,
})

# Add loadings for each PC
for i in range(pca_components.shape[1]):
    pca_importance_df[f'PC{i+1}_loading'] = pca_components[:, i]

# Sort by importance (descending)
pca_importance_df = pca_importance_df.sort_values('importance', ascending=False).reset_index(drop=True)

# Save PCA importance to CSV
pca_importance_output_path = output_path.replace('.parquet', '_pca_feature_importance.csv')
pca_importance_df.to_csv(pca_importance_output_path, index=False)
print(f"Saved PCA feature importance to: {pca_importance_output_path}")

# Save explained variance to CSV
variance_df = pd.DataFrame({
    'PC': [f'PC{i+1}' for i in range(len(explained_variance_ratio))],
    'explained_variance_ratio': explained_variance_ratio,
    'cumulative_variance_ratio': np.cumsum(explained_variance_ratio)
})
variance_output_path = output_path.replace('.parquet', '_pca_explained_variance.csv')
variance_df.to_csv(variance_output_path, index=False)
print(f"Saved PCA explained variance to: {variance_output_path}")