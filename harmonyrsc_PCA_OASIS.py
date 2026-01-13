import sys
import numpy as np
import pandas as pd
import anndata
import rapids_singlecell as rsc




# Load data
input_path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/profiles/Dec8_OASIS_HepaRG_Batches_clean.parquet"
input_agg_path = sys.argv[2] if len(sys.argv) > 2 else "data/raw/profiles/Dec8_OASIS_HepaRG_Batches_clean_agg.parquet"
output_path = sys.argv[3] if len(sys.argv) > 3 else "data/intermediate/profiles/Dec8_OASIS_HepaRG_Batches_clean_harmony.parquet"
batch_key = sys.argv[4] if len(sys.argv) > 4 else "Metadata_Source"
n_clusters = int(sys.argv[5]) if len(sys.argv) > 5 else 500
n_pca = int(sys.argv[6]) if len(sys.argv) > 6 else 30

print(f"Parameters: n_clusters={n_clusters}, n_pca={n_pca}, batch_key={batch_key}")

# Load the actuall data
df = pd.read_parquet(input_path)

# Load the aggregated data, which will be used for features selection (It has already been feature selected)
df_agg = pd.read_parquet(input_agg_path)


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


# Find the feature columns present in both datasets
feats_cols_df = [c for c in df.columns if not c.startswith("Metadata_")]
feats_cols_agg_df = [c for c in df_agg.columns if not c.startswith("Metadata_")]

# Take the intersection excluding columns that end with _X or _Y
feats_cols_agg_df = [c for c in feats_cols_agg_df if not c.endswith(("_X", "_Y"))]

#Black listed features:
black_list = ['Cytoplasm_Intensity_MassDisplacement_Brightfield',
       'Cells_Intensity_IntegratedIntensity_DNA',
       'Image_ImageQuality_LocalFocusScore_OrigDNA_10',
       'Image_ImageQuality_LocalFocusScore_OrigMito_20',
       'Image_ImageQuality_LocalFocusScore_OrigBrightfield_20',
       'Image_ImageQuality_LocalFocusScore_OrigMito_50',
       'Image_Texture_AngularSecondMoment_Mito_10_01_256',
       'Image_Texture_AngularSecondMoment_RNA_10_03_256',
       'Image_ImageQuality_LocalFocusScore_OrigRNA_20',
       'Image_ImageQuality_LocalFocusScore_OrigAGP_20',
       'Image_ImageQuality_PercentMaximal_OrigMito',
       'Image_ImageQuality_LocalFocusScore_OrigER_20',
       'Image_ImageQuality_LocalFocusScore_OrigRNA_50',
       'Image_ImageQuality_LocalFocusScore_OrigAGP_50',
       'Image_ImageQuality_LocalFocusScore_OrigER_50',
       'Image_ImageQuality_LocalFocusScore_OrigDNA_20',
       'Nuclei_ObjectSkeleton_NumberNonTrunkBranches_mito_skel',
       'Cytoplasm_RadialDistribution_FracAtD_mito_tubeness_11of20',
       'Image_ImageQuality_LocalFocusScore_OrigDNA_50',
       'Image_Intensity_PercentMaximal_Brightfield_BackgroundOnly']

feats_cols_agg_df = [c for c in feats_cols_agg_df if c not in black_list]

feat_cols = np.intersect1d(feats_cols_df, feats_cols_agg_df)


feats = df[[c for c in df.columns if c in feat_cols]].values

print("Number of NA features:", np.sum(np.isnan(feats)))

# Handle NaN values
feats = np.nan_to_num(feats, nan=0.0)
feats = np.clip(feats, np.percentile(feats, 0.5, axis=0), np.percentile(feats, 99.5, axis=0))

# Create AnnData with explicit string index
adata = anndata.AnnData(X=feats, obs=meta)

print(f"Original shape: {adata.shape}")

# Run PCA first
rsc.tl.pca(adata, n_comps=n_pca)
print(f"PCA complete: {adata.obsm['X_pca'].shape}")

# Show the percentage of variance explained by the selected PCA components, as percentage with two decimal place 
explained_variance_ratio = adata.uns['pca']['variance_ratio']
print(f"Total variance explained: {np.sum(explained_variance_ratio) * 100:.4f}%")
print("Per-component variance:")
for i, var in enumerate(explained_variance_ratio, 1):
    print(f"  PC{i}: {var * 100:.4f}%")


# Run harmony on PCA coordinates (use GEMM to avoid CUDA alignment issues)
rsc.pp.harmony_integrate(adata, key=batch_key, use_gemm=True, n_clusters=n_clusters, max_iter_harmony=200)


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
original_feature_cols = feat_cols
reconstructed_df = pd.DataFrame(reconstructed_features, columns=original_feature_cols, index=adata.obs.index)

# Add original metadata columns
for col in adata.obs.columns:
    reconstructed_df[col] = adata.obs[col].values

# Generate output path for reconstructed features
reconstructed_output_path = output_path.replace('.parquet', '_reconstructed.parquet')
reconstructed_df.to_parquet(reconstructed_output_path)
print(f"Saved reconstructed features to: {reconstructed_output_path}")


##############################################################################################
############################# Calculate the post norm correlations ###########################
##############################################################################################

from feature_similarity_utils import assess_feature_similarity, visualize_harmony_stages

# Run complete feature similarity assessment
output_base_path = output_path.replace('.parquet', '')
assess_feature_similarity(
    pre_features=feats,
    post_features=reconstructed_features,
    feature_names=original_feature_cols,
    output_base_path=output_base_path,
    pca_components=adata.varm['PCs'],
    explained_variance_ratio=adata.uns['pca']['variance_ratio']
)

# Visualize UMAP across all processing stages
umap_output_path = f"{output_base_path}_umap_comparison.png"
visualize_harmony_stages(
    original_features=feats,
    pca_features=adata.obsm['X_pca'],
    harmony_pca_features=adata.obsm['X_pca_harmony'],
    reconstructed_features=reconstructed_features,
    color_labels=adata.obs[batch_key].values,
    output_path=umap_output_path
)