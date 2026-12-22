# scCCVGBen Data Inventory Summary
Generated: 2026-04-23

## Overview
| Modality | Count |
|----------|-------|
| scRNA    |   158 |
| scATAC   |   187 |
| **Total**| **345** |

---

## scRNA Distribution

### By Tissue
| Tissue | Count | % | Bar |
|--------|------:|---|-----|
| unknown                        |    50 |  31.6% | ██████ |
| bone_marrow_blood              |    33 |  20.9% | ████ |
| brain_neural                   |    16 |  10.1% | ██ |
| breast                         |    10 |   6.3% | █ |
| lung                           |     9 |   5.7% | █ |
| pancreas                       |     8 |   5.1% | █ |
| muscle                         |     6 |   3.8% |  |
| stem_cell                      |     5 |   3.2% |  |
| liver                          |     5 |   3.2% |  |
| immune                         |     4 |   2.5% |  |
| stomach                        |     4 |   2.5% |  |
| skin                           |     3 |   1.9% |  |
| kidney                         |     2 |   1.3% |  |
| teeth                          |     1 |   0.6% |  |
| pituitary                      |     1 |   0.6% |  |

### By Organism
| Organism | Count | % | Bar |
|----------|------:|---|-----|
| unknown                        |   100 |  63.3% | ████████████ |
| mouse                          |    30 |  19.0% | ███ |
| human                          |    28 |  17.7% | ███ |

### Top Provenance Directories
| Directory | Count |
|-----------|------:|
| /path/to/DATA | 18 |
| /path/to/data | 17 |
| /path/to/CancerDatasets | 16 |
| /path/to/DevelopmentDatasets | 15 |
| /path/to/CODEVAE/code_batch_2000 | 14 |
| /path/to/DevelopmentDatasets2 | 12 |
| /path/to/CancerDatasets2 | 12 |
| /path/to/SCRL/data | 12 |
| /path/to/SCFOCUS/export_datas | 10 |
| /path/to/LAIOR/scRNA-seq_data | 8 |

---

## scATAC Distribution

### By Tissue
| Tissue | Count | % | Bar |
|--------|------:|---|-----|
| unknown                        |   122 |  65.2% | █████████████ |
| bone_marrow_blood              |    26 |  13.9% | ██ |
| atac_generic                   |    23 |  12.3% | ██ |
| brain_neural                   |     6 |   3.2% |  |
| prostate                       |     3 |   1.6% |  |
| immune                         |     2 |   1.1% |  |
| monocyte                       |     2 |   1.1% |  |
| lung                           |     2 |   1.1% |  |
| skin                           |     1 |   0.5% |  |

### By Organism
| Organism | Count | % | Bar |
|----------|------:|---|-----|
| unknown                        |   147 |  78.6% | ███████████████ |
| human                          |    34 |  18.2% | ███ |
| mouse                          |     6 |   3.2% |  |

### Top Provenance Directories
| Directory | Count |
|-----------|------:|
| /path/to/ATAC_data | 124 |
| /path/to/ATAC_data/GSE192947_RAW | 11 |
| /path/to/DATA/10x_scATAC_h5 | 10 |
| /path/to/processed_datasets | 10 |
| /path/to/ATAC_data/GSE266511_RAW | 9 |
| /path/to/ATAC_data/GSE211155_RAW | 8 |
| /path/to/ATAC_data/GSE284492_RAW | 3 |
| /path/to/ATAC_data/GSE199556_RAW | 2 |
| /path/to/ATAC_data/GSE292195_RAW | 2 |
| /path/to/Spatial_data | 2 |

---

## Duplicate GSE Alerts
_Same GSE accession found in multiple provenance directories (h5ad/h5_10x files only):_

- **GSE115571**: /path/to/DevelopmentDatasets2, /path/to/CODEVAE/code_batch_2000
- **GSE120446**: /path/to/DevelopmentDatasets, /path/to/DATA, /path/to/data
- **GSE123902**: /path/to/CancerDatasets, /path/to/CODEVAE/code_batch_2000
- **GSE132509**: /path/to/CancerDatasets, /path/to/CODEVAE/code_batch_2000
- **GSE144024**: /path/to, /path/to/DevelopmentDatasets, /path/to/DATA, /path/to/data
- **GSE145929**: /path/to/DevelopmentDatasets2, /path/to/CODEVAE/code_batch_2000
- **GSE148218**: /path/to/CancerDatasets, /path/to/CODEVAE/code_batch_2000
- **GSE149655**: /path/to/CancerDatasets2, /path/to/CODEVAE/code_batch_2000
- **GSE163558**: /path/to/CancerDatasets2, /path/to/CODEVAE/code_batch_2000
- **GSE168181**: /path/to/CancerDatasets2, /path/to/CODEVAE/code_batch_2000
- **GSE183904**: /path/to/CancerDatasets, /path/to/CODEVAE/code_batch_2000
- **GSE206767**: /path/to/ATAC_data, /path/to/ATAC_data/GSE206767_filtered_peak_bc_matrix
- **GSE213740**: /path/to/DevelopmentDatasets2, /path/to/CODEVAE/code_batch_2000
- **GSE222002**: /path/to/CancerDatasets, /path/to/CODEVAE/code_batch_2000
- **GSE225857**: /path/to/CancerDatasets2, /path/to/CODEVAE/code_batch_2000
- **GSE226824**: /path/to/DevelopmentDatasets, /path/to/DATA, /path/to/data
- **GSE228499**: /path/to/CancerDatasets2, /path/to/CODEVAE/code_batch_2000
- **GSE262288**: /path/to/CancerDatasets, /path/to/CODEVAE/code_batch_2000
- **GSE52529**: /path/to/DATA, /path/to/data
- **GSE84133**: /path/to/DATA, /path/to/data
- **GSM5124061**: /path/to/ATAC_data, /path/to/ATAC_data/GSM5124061_PDX_390_vehicle_peak_bc_matrix
- **GSM5769453**: /path/to/ATAC_data, /path/to/ATAC_data/GSE192947_RAW
- **GSM5769454**: /path/to/ATAC_data, /path/to/ATAC_data/GSE192947_RAW
- **GSM5769456**: /path/to/ATAC_data, /path/to/ATAC_data/GSE192947_RAW
- **GSM5769460**: /path/to/ATAC_data, /path/to/ATAC_data/GSE192947_RAW
- **GSM5769461**: /path/to/ATAC_data, /path/to/ATAC_data/GSE192947_RAW
- **GSM5769462**: /path/to/ATAC_data, /path/to/ATAC_data/GSE192947_RAW
- **GSM5769463**: /path/to/ATAC_data, /path/to/ATAC_data/GSE192947_RAW
- **GSM5975165**: /path/to/ATAC_data, /path/to/ATAC_data/GSE199556_RAW
- **GSM5975166**: /path/to/ATAC_data, /path/to/ATAC_data/GSE199556_RAW
- **GSM6449878**: /path/to/ATAC_data, /path/to/ATAC_data/GSE211155_RAW
- **GSM6449879**: /path/to/ATAC_data, /path/to/ATAC_data/GSE211155_RAW
- **GSM6449880**: /path/to/ATAC_data, /path/to/ATAC_data/GSE211155_RAW
- **GSM6449881**: /path/to/ATAC_data, /path/to/ATAC_data/GSE211155_RAW
- **GSM6449882**: /path/to/ATAC_data, /path/to/ATAC_data/GSE211155_RAW
- **GSM6449883**: /path/to/ATAC_data, /path/to/ATAC_data/GSE211155_RAW
- **GSM6449884**: /path/to/ATAC_data, /path/to/ATAC_data/GSE211155_RAW
- **GSM6449885**: /path/to/ATAC_data, /path/to/ATAC_data/GSE211155_RAW
- **GSM7056609**: /path/to/ATAC_data, /path/to/ATAC_data/GSE225803_RAW
- **GSM8248668**: /path/to/ATAC_data, /path/to/ATAC_data/GSE266511_RAW
- **GSM8248669**: /path/to/ATAC_data, /path/to/ATAC_data/GSE266511_RAW
- **GSM8248670**: /path/to/ATAC_data, /path/to/ATAC_data/GSE266511_RAW
- **GSM8248671**: /path/to/ATAC_data, /path/to/ATAC_data/GSE266511_RAW
- **GSM8248672**: /path/to/ATAC_data, /path/to/ATAC_data/GSE266511_RAW
- **GSM8248673**: /path/to/ATAC_data, /path/to/ATAC_data/GSE266511_RAW
- **GSM8248674**: /path/to/ATAC_data, /path/to/ATAC_data/GSE266511_RAW
- **GSM8248675**: /path/to/ATAC_data, /path/to/ATAC_data/GSE266511_RAW
- **GSM8248676**: /path/to/ATAC_data, /path/to/ATAC_data/GSE266511_RAW
- **GSM8685152**: /path/to/ATAC_data, /path/to/ATAC_data/GSE284492_RAW
- **GSM8685155**: /path/to/ATAC_data, /path/to/ATAC_data/GSE284492_RAW
- **GSM8685177**: /path/to/ATAC_data, /path/to/ATAC_data/GSE284492_RAW
- **GSM8852347**: /path/to/ATAC_data, /path/to/ATAC_data/GSE292195_RAW
- **GSM8852349**: /path/to/ATAC_data, /path/to/ATAC_data/GSE292195_RAW

---

## Large Files Skipped (>5 GB)
- `/path/to/DevelopmentDatasets2/GSE225948_bloodMmStrokeDev.h5ad`
- `/path/to/CancerDatasets/GSE183904_GastricHmCancer.h5ad`
- `/path/to/CancerDatasets/GSE123813_bccHmCancer.h5ad`
- `/path/to/CancerDatasets2/GSE120575_melanomaHmCancer.h5ad`
- `/path/to/SCRL/WT_0311.h5ad`

---

## Files With Read Errors / Timeouts
_None._

---

## RAW / Unexpanded Archives
_Directories or tarballs not yet converted to h5ad:_

### scATAC RAW Directories
- `/path/to/ATAC_data/GSE190162_RAW`
- `/path/to/ATAC_data/GSE192947_RAW`
- `/path/to/ATAC_data/GSE199556_RAW`
- `/path/to/ATAC_data/GSE211155_RAW`
- `/path/to/ATAC_data/GSE225803_RAW`
- `/path/to/ATAC_data/GSE266511_RAW`
- `/path/to/ATAC_data/GSE275786_RAW.`
- `/path/to/ATAC_data/GSE284492_RAW`
- `/path/to/ATAC_data/GSE292195_RAW`
- `/path/to/SCRL/data/GSE117498_RAW`
- `/path/to/SCRL/data/GSE137540_RAW`

### scRNA RAW Directories / Tarballs
- `/path/to/SCRL/data/AML`
- `/path/to/SCRL/data/DentateGyrus`
- `/path/to/SCRL/data/Gastrulation`
- `/path/to/SCRL/data/moignard15`
- `/path/to/SCRL/data/paul15`
- `/path/to/SCRL/data/GSE137540_RAW.tar`
- `/path/to/SCRL/data/GSE185834_RAW.tar`
- `/path/to/SCRL/data/GSE185991_RAW.tar`
