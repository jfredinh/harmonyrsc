## Overview of steps

Startup environment
``` bash
pixi install 
pixi shell
```

Create data folder
``` bash
mkdir -p data/raw/profiles
mkdir -p data/intermediate/profiles
```

Copy over the well level profiles
``` bash
cp /data/users/shenrunx/oasis/2025_04_13_OASIS_CellPainting/01_snakemake/outputs/Dec8_OASIS_HepaRG_Batches_clean/mad_featselect/profiles/mad_featselect.parquet data/raw/profiles/Dec8_OASIS_HepaRG_Batches_clean.parquet
```
Copy over the aggregated profiles to filter out features

``` bash
cp /data/users/shenrunx/oasis/2025_04_13_OASIS_CellPainting/01_snakemake/outputs/Dec8_OASIS_HepaRG_Batches_clean/mad_featselect/aggregated_profiles/agg.parquet data/raw/profiles/Dec8_OASIS_HepaRG_Batches_clean_agg.parquet
```


This file is of size ```[59321 rows x 988 columns]```

With 34 Metadata Columns:
``` python
['Metadata_Plate_Map', 'Metadata_Plate', 'Metadata_Source',
       'Metadata_Well', 'Metadata_Broad_ID', 'Metadata_Concentration',
       'Metadata_Perturbation', 'Metadata_Log10Conc', 'Metadata_OASIS_ID',
       'Metadata_DTXSID', 'Metadata_Compound', 'Metadata_Inchikey',
       'Metadata_Axiom', 'Metadata_well_type', 'Metadata_Plate_Map_right',
       'Metadata_Source_right', 'Metadata_BatchId',
       'Metadata_Concentration_right', 'Metadata_Broad_ID_right',
       'Metadata_Perturbation_right', 'Metadata_Log10Conc_right',
       'Metadata_OASIS_ID_right', 'Metadata_DTXSID_right',
       'Metadata_Compound_right', 'Metadata_Inchikey_right',
       'Metadata_Axiom_right', 'Metadata_well_type_right',
       'Metadata_Site_Count', 'Metadata_Count_Cells',
       'Metadata_Count_CellsIncludingEdges', 'Metadata_Count_Cytoplasm',
       'Metadata_Count_Nuclei', 'Metadata_Count_NucleiIncludingEdges',
       'Metadata_Object_Count']
```


Remove these columns:

```
'Cells_AreaShape_BoundingBoxMaximum_Y',
'Cells_AreaShape_BoundingBoxMinimum_X',
'Cells_AreaShape_BoundingBoxMinimum_Y',
```

