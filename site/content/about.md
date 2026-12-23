---
title: "About"
heading: "About scCCVGBen"
lead: "A benchmark of graph-based representation learning on 200 single-cell data sets, 100 scRNA-seq and 100 scATAC-seq. This site documents its data sets, methods and metrics."
description: "How the 200 data sets of scCCVGBen were described and preprocessed, how to cite the article in Frontiers in Genetics, and where the code and the lists are."
weight: 90
---

## Metadata of the data sets

Species, tissue, submission date and PubMed numbers come from GEO, fetched with GEOparse. The raw records are in `data/geo_metadata_cache.json` in the repository.

## Preprocessing

Before training, every data set goes through the steps of its assay.

| Assay | Steps |
|-------|-------|
| scRNA-seq | normalize_total(1e4), log1p, 2,000 highly variable genes, subsample of 3,000 cells |
| scATAC-seq | TF-IDF, 2,000 highly variable peaks, LSI(50), subsample of 3,000 cells |

The code is in `scccvgben/data/preprocessing.py`.

## Cite

**scCCVGBen for Benchmarking of Single-Cell Representation Learning Anchored on a Centroid-Coupled Variational Graph Attention Autoencoder across scRNA-seq and scATAC-seq**

Fu, Z.<sup>#</sup>, Fu, J.<sup>#</sup>, Chen, C.<sup>#</sup>, Zhang, K., Wang, J.<sup>\*</sup>, Ran, T.<sup>\*</sup>, Wang, S.<sup>\*</sup>

*Frontiers in Genetics*, 2026. [doi:10.3389/fgene.2026.1822168](https://doi.org/10.3389/fgene.2026.1822168)

## Code

[github.com/PeterPonyu/scCCVGBen](https://github.com/PeterPonyu/scCCVGBen), MIT licence. `REPRODUCE.md` in the repository gives the steps from the data to the figures.

## Files of this site

[datasets.json](../datasets.json), [methods.json](../methods.json), [metrics.json](../metrics.json) and [summary.json](../summary.json) hold everything that the pages show.

## Related sites

[scCCVGBen cards](https://peterponyu.github.io/scccvgben-next/) shows the same records as marks that can be regrouped. [SCPortal](https://peterponyu.github.io/scportal/) holds the data sets, metrics and models of all benchmark sites. [AutoSelect](https://peterponyu.github.io/scportal/autoselect/) on that site goes from a question about the data to a method; its scores are examples. The [index of all public sites](https://peterponyu.github.io/resources/) finds every page of a data set, a metric or a method.
