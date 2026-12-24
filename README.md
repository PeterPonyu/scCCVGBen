# scCCVGBen

[![PyPI](https://img.shields.io/pypi/v/scccvgben.svg)](https://pypi.org/project/scccvgben/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24272134.svg)](https://doi.org/10.5281/zenodo.24272134)

A 200-dataset single-cell representation-learning benchmark and a Python
package for the centroid-coupled variational graph attention autoencoder
(100 scRNA-seq + 100 scATAC-seq, balanced).

The repository carries:

- the dataset catalogue with GEO-verified metadata,
- the method and metric registries,
- the Python package used to regenerate the benchmark,
- the Hugo source for the public site,
- the source of the cards site (`webapp/`), an overview of the same records.

## Install

```bash
pip install scccvgben
```

This installs PyTorch 2.15 or older: PyTorch 2.16 removed `torch.jit.script`, which PyTorch Geometric 2.8.1 still needs.

The reference graph model also needs `torch-sparse` and `torch-scatter`, in builds that match your PyTorch. The newest ones are for PyTorch 2.12:

```bash
pip install "scccvgben[sparse]" "torch==2.12.*" -f https://data.pyg.org/whl/torch-2.12.0+cpu.html
```

For a GPU, put your CUDA version in place of `cpu`, for example `cu130`. To regenerate the benchmark, clone the repository and install `".[dev,full]"` the same way.

## Reproduce

See [`REPRODUCE.md`](https://github.com/PeterPonyu/scCCVGBen/blob/main/REPRODUCE.md). Sweep scripts are idempotent and resume
per `(dataset, method)` row.

## Layout

- `scccvgben/` — Python package
- `scripts/` — data curation and sweep runners
- `data/` — dataset metadata CSVs
- `figures/` — generated figures (raw screenshots in `figures/site_shots/` stay local)
- `site/` — Hugo source for the public site
- `webapp/` — source of the cards site
- `tests/` — smoke tests

## Figures

- **Figure 1 — site and benchmark overview.** Render with `scripts/make_figure1_site.py`.
- **Figure 2 — model architecture and benchmark axes.** Render with `scripts/make_figure2_model_architecture.py`.
- Generated figure binaries are not committed.
- The figures use Arial if it is installed or if `SCCCVGBEN_FONT_DIR` names a folder that holds it, otherwise Liberation Sans or DejaVu Sans. Arial is not a free font and is not part of this repository.

## Sites

- Hugo public site: <https://peterponyu.github.io/scCCVGBen/>
- Cards site: <https://peterponyu.github.io/scccvgben-next/>

## Citation

If you use scCCVGBen, please cite the article:

> Fu Z, Fu J, Chen C, Zhang K, Wang J, Ran T, Wang S. scCCVGBen for benchmarking of single-cell representation learning anchored on a centroid-coupled variational graph attention autoencoder across scRNA-seq and scATAC-seq. *Frontiers in Genetics*. 2026;17:1822168. https://doi.org/10.3389/fgene.2026.1822168

```bibtex
@article{fu2026scccvgben,
  author  = {Fu, Zeyu and Fu, Jiawei and Chen, Chunlin and Zhang, Keyang and Wang, Junping and Ran, Tianfei and Wang, Song},
  title   = {scCCVGBen for benchmarking of single-cell representation learning anchored on a centroid-coupled variational graph attention autoencoder across scRNA-seq and scATAC-seq},
  journal = {Frontiers in Genetics},
  volume  = {17},
  pages   = {1822168},
  year    = {2026},
  doi     = {10.3389/fgene.2026.1822168}
}
```

GitHub's "Cite this repository" button reads the same record from `CITATION.cff`.

## License

MIT — see [`LICENSE`](https://github.com/PeterPonyu/scCCVGBen/blob/main/LICENSE).
