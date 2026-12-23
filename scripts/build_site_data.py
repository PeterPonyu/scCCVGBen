#!/usr/bin/env python3
"""build_site_data.py — generate Hugo site data + content from benchmark artifacts.

Inputs:
  data/benchmark_manifest.csv      — 200 rows, 15 cols, manifest metadata
  data/benchmark_summary.json      — aggregated counts + rules

Outputs:
  site/data/datasets.json          — array of 200 data set records
  site/data/methods.json           — 32 methods in 3 groups
  site/data/metrics.json           — 20 metrics in 3 families
  site/data/summary.json           — counts of the benchmark
  site/static/*.json               — the same four files, for download
  site/content/*/*.md              — one page per record (its address; the facts come from site/data)

Both public sites read site/data: the atlas (site/, Hugo) and the cards (webapp/).

Usage:
  python scripts/build_site_data.py
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
SITE = REPO / "site"
DATA_OUT = SITE / "data"          # Hugo templates read from here (.Site.Data)
STATIC_OUT = SITE / "static"      # files here are copied 1:1 to public/ (for fetch())
CONTENT_OUT = SITE / "content"
VALIDATION = REPO / "data" / "data_validation.csv"


def _dump_json_dual(obj, name: str) -> None:
    """Write the same JSON to both data/ (server-side) and static/ (client-side fetch)."""
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    STATIC_OUT.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, indent=2, ensure_ascii=False)
    (DATA_OUT / f"{name}.json").write_text(payload, encoding="utf-8")
    (STATIC_OUT / f"{name}.json").write_text(payload, encoding="utf-8")


def _clean_value(value, default: str = "") -> str:
    """Return a display-safe scalar, treating pandas/CSV missing values as empty."""
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except TypeError:
        pass
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "nat"}:
        return default
    return text


# ─────────────────────────────── Datasets ────────────────────────────────

def _public_id(filename_key: str, gse: str, modality: str, idx: int) -> str:
    """Map an internal filename_key to a public-safe identifier.

    Public site IDs must NEVER expose internal sample suffixes ("_new",
    "_filtered_peak_bc_matrix", "_LungAdreHmCancer"), short internal aliases
    ("irall", "wtko", "hemato"), or any descriptive subset path. Only the GEO
    accession (GSE/GSM) is published. Where multiple datasets share a GSE,
    a numeric suffix disambiguates ("GSE145929-1", "GSE145929-2") without
    revealing the internal grouping.

    Resolution order:
      1. If a GSE/GSM accession is available → use it (with -N suffix if
         several rows share the same accession).
      2. Otherwise → fall back to a stable opaque token ``ds-<modality>-<idx>``
         so an internal alias never leaks.
    """
    gse_clean = (gse or "").strip().upper()
    if gse_clean and (gse_clean.startswith("GSE") or gse_clean.startswith("GSM")):
        return gse_clean
    return f"ds-{modality.lower()}-{idx:03d}"


_FILENAME_SUFFIX_RE = re.compile(
    r"_(?:new|filtered_peak_bc_matrix|filtered_feature_bc_matrix"
    r"|LungAdreHmCancer|BreastHmCancer|HmCancer|MmCancer|HmDev|MmDev|MmAged|HmAged"
    r"|PanSci_\w+_adata)\b",
    flags=re.IGNORECASE,
)
# Strip "GSE\d+_" or "GSM\d+_" filename-leading accession prefix when the
# remainder is the internal sample tag (i.e. the value started life as an
# h5ad filename copied into a description/title).
_FILENAME_FULL_RE = re.compile(
    r"\bGS[EM]\d+_[A-Za-z0-9_]+_(?:filtered|adata|new|HmCancer|MmCancer|HmDev|MmDev|HmAged|MmAged)\b"
)
_ACCESSION_ONLY_RE = re.compile(r"^GS[EM]\d+(?:-\d+)?$", flags=re.IGNORECASE)
_PRIVATE_ACCESSION_RE = re.compile(r"\b(?:GSE266511|GSM82486(?:68|69|70|72|73|75))\b")
_FILENAME_TOKEN_RE = re.compile(
    r"\b(?:GS[EM]\d+[_-]?[A-Za-z0-9_-]*(?:Hm|Mm|PBMC|Cancer|Dev|Aged|filtered|cellranger|adata|PanSci)[A-Za-z0-9_-]*"
    r"|[A-Za-z]{1,6}_GS[EM]\d+[A-Za-z0-9_-]*)\b",
    flags=re.IGNORECASE,
)


def _sanitize_text(s: str, *, internal_aliases: tuple[str, ...] = ("irall", "wtko", "hemato")) -> str:
    """Strip internal aliases and filename suffixes from any free-form text
    that might be exposed publicly (description, geo_title, source_name).

    Strategy:
      1. If the text *is* a filename-shaped token like
         ``GSE123902_LungAdreHmCancer`` or ``GSE247719_PanSci_05_Muscle_adata``,
         drop everything after the GSE accession (keep the accession only).
      2. Remove case-insensitive matches of internal alias tokens
         (``irall`` / ``wtko`` / ``hemato``).
      3. Strip remaining filename-only suffixes that may appear inside
         longer free-form text.
      4. Collapse whitespace.
    """
    if not s:
        return ""
    out = s.strip()
    out = _PRIVATE_ACCESSION_RE.sub("", out)
    # Whole-string filename → reduce to GSE/GSM accession only.
    # Triggers when the value is exactly "<accession>_<anything>" AND contains
    # any internal-suffix marker (filename suffix, sample tag, or sequencer
    # output token like ``_cellrangerGenome``).
    m = re.fullmatch(r"(GS[EM]\d+)_[A-Za-z0-9_]+", out)
    if m and (
        out.lower().endswith(("_new", "_adata", "_filtered_peak_bc_matrix",
                               "_filtered_feature_bc_matrix"))
        or _FILENAME_SUFFIX_RE.search(out)
        or "_filtered_peak_bc_matrix" in out.lower()
        or "_filtered_feature_bc_matrix" in out.lower()
        or "_cellranger" in out.lower()
        or "_pansci_" in out.lower()
    ):
        return m.group(1)
    # Drop internal aliases
    for alias in internal_aliases:
        out = re.sub(rf"\b{re.escape(alias)}\b", "", out, flags=re.IGNORECASE)
    # Drop any filename-shaped substring
    out = _FILENAME_FULL_RE.sub("", out)
    out = _FILENAME_TOKEN_RE.sub("", out)
    # Drop bare filename suffixes
    out = _FILENAME_SUFFIX_RE.sub("", out)
    out = re.sub(r"\s{2,}", " ", out).strip(" -_")
    return out


def _is_restricted_row(*values: str) -> bool:
    text = " ".join(_clean_value(v) for v in values)
    return bool(
        _PRIVATE_ACCESSION_RE.search(text)
        or re.search(r"reviewer-private|private GEO|scheduled for public release", text, re.IGNORECASE)
    )


def _public_description(*candidates: str, accession: str = "") -> str:
    """Return the first useful public-safe description from manifest/GEO text.

    Manifest ``description`` occasionally copied the local filename stem.  When
    sanitisation reduces a field to an accession only, prefer the GEO title or
    source-name text so the public site remains informative without leaking
    internal sample aliases or file stems.
    """
    for candidate in candidates:
        cleaned = _sanitize_text(_clean_value(candidate))
        if not cleaned:
            continue
        if accession and cleaned.upper() == accession.upper():
            continue
        if _ACCESSION_ONLY_RE.fullmatch(cleaned):
            continue
        return cleaned
    return accession or "Public GEO metadata entry"


def _load_validation_counts() -> dict[str, int]:
    """Load private validation counts for internal reconciliation only.

    The validation file contains absolute local paths and is never published;
    only the numeric ``n_obs`` values are used to fill manifest rows where
    ``cell_count`` was missing.
    """
    if not VALIDATION.exists():
        return {}
    try:
        df = pd.read_csv(VALIDATION)
    except Exception:
        return {}
    counts: dict[str, int] = {}
    for _, r in df.iterrows():
        key = _clean_value(r.get("filename_key"))
        if not key:
            continue
        try:
            n_obs = int(float(r.get("n_obs", 0)))
        except Exception:
            n_obs = 0
        if n_obs > 0:
            counts[key] = n_obs
    return counts


# The benchmark table (data/benchmark_manifest.csv) stays as published. Where GEO names another species for a sample, the sites follow GEO.
SPECIES_IN_GEO = {"GSM8948080": "mouse"}  # "human" in the table; GEO: Mus musculus, lung, CD4 T cells


def build_datasets() -> list[dict]:
    """Load benchmark_manifest.csv and normalise into site-friendly JSON.

    The published site never exposes ``filename_key`` or any internal
    sample alias — only the GEO accession (with disambiguation suffix when a
    single GSE has multiple samples) and sanitised metadata.
    """
    src = REPO / "data" / "benchmark_manifest.csv"
    df = pd.read_csv(src)
    rows: list[dict] = []
    validation_counts = _load_validation_counts()

    # Track GSE collisions so we can append -1, -2 suffixes without exposing
    # the original filename suffix.
    seen_pub_id: dict[str, int] = {}
    restricted_seen = 0

    for idx, (_, r) in enumerate(df.iterrows()):
        gse = _clean_value(r.get("gse_extract")) or _clean_value(r.get("GSE"))
        modality = _clean_value(r.get("modality"))
        modality_display = {"scrna": "scRNA", "scatac": "scATAC"}.get(
            modality.lower(), modality
        )
        species = _clean_value(r.get("species_corrected")) or _clean_value(r.get("species"), "unknown")
        species = SPECIES_IN_GEO.get(gse, species)
        tissue = _clean_value(r.get("tissue"), "unknown")
        filename_key = _clean_value(r.get("filename_key"))
        try:
            cell_count = int(float(r.get("cell_count", 0)))
        except Exception:
            cell_count = 0
        cell_count_status = "reported"
        if cell_count <= 0:
            cell_count = validation_counts.get(filename_key, 0)
            cell_count_status = "validated_n_obs" if cell_count > 0 else "not_reported"
        geo_title   = _sanitize_text(_clean_value(r.get("geo_title")))
        geo_url     = _clean_value(r.get("scrna_geo_source")) or _accession_url(gse)
        pubmed      = _clean_value(r.get("geo_pubmed_id"))
        subdate     = _clean_value(r.get("geo_submission_date"))
        source_name = _sanitize_text(_clean_value(r.get("geo_source_name")))
        restricted = _is_restricted_row(
            filename_key,
            gse,
            _clean_value(r.get("description")),
            geo_title,
            source_name,
            geo_url,
        )
        description = _public_description(
            _clean_value(r.get("description")),
            geo_title,
            source_name,
            accession=gse,
        )

        if restricted:
            restricted_seen += 1
            pub_id = f"restricted-{modality.lower()}-{restricted_seen:03d}"
            gse = "restricted"
            geo_url = ""
            pubmed = ""
            subdate = ""
            geo_title = "Restricted-access scATAC immune-response benchmark record"
            description = (
                "Restricted-access benchmark record retained for cohort-level "
                "reproducibility without disclosing nonpublic accession details."
            )
            source_name = "blood"
        else:
            # Compute public-safe identifier (GSE accession only — no filename leak)
            pub_id = _public_id(filename_key, gse, modality, idx)
            seen_pub_id[pub_id] = seen_pub_id.get(pub_id, 0) + 1
            if seen_pub_id[pub_id] > 1:
                pub_id = f"{pub_id}-{seen_pub_id[pub_id]}"

        canon_tissue = _slugify_tissue(tissue, source_name, description, geo_title)

        rows.append({
            "id": pub_id,                 # public-facing identifier (GSE accession or opaque token)
            "GSE": gse,
            "modality": modality_display,
            "species": species,
            "tissue": canon_tissue,
            "cell_count": cell_count,
            "category": canon_tissue,
            "description": description,
            "geo_title": geo_title,
            "geo_url": geo_url,
            "pubmed_id": pubmed,
            "submission_date": subdate,
            "source_name": source_name,
            "cell_count_status": cell_count_status,
            "release_status": "restricted" if restricted else "public",
            # NOTE: ``filename_key`` deliberately omitted — this internal
            # identifier may contain unpublished sample suffixes and project
            # aliases that must not leak to the public site.
        })
    return rows


TISSUE_KEYWORDS = [
    ("lung",        ["lung", "pulmonary", "airway", "bronchial", "alveol", "balf"]),
    ("liver",       ["liver", "hepat"]),
    ("brain",       ["brain", "cortex", "hippocamp", "cerebell", "neural", "neuron",
                     "dentate", "microglia", "glioma", "astrocy"]),
    ("blood",       ["blood", "pbmc", "peripheral", "lymphocyt", "leukocyt", "immune"]),
    ("bone_marrow", ["bone marrow", "marrow", "bm ", "hsc", "hematopoi", "hemat"]),
    ("breast",      ["breast", "mammary"]),
    ("pancreas",    ["pancrea", "islet", "endocrine", "beta cell"]),
    ("kidney",      ["kidney", "renal", "nephron"]),
    ("heart",       ["heart", "cardiac", "myocard"]),
    ("gut",         ["gut", "intestin", "colon", "ileum", "jejunum", "crypt", "duodenum"]),
    ("stomach",     ["stomach", "gastric"]),
    ("skin",        ["skin", "melanoma", "melanocyt", "epiderm", "bcc", "scc"]),
    ("muscle",      ["muscle", "muscular", "myoblast", "skeletal"]),
    ("retina",      ["retina", "eye", "macula"]),
    ("thymus",      ["thymus", "thymic"]),
    ("ovary",       ["ovary", "ovari"]),
    ("testis",      ["testis", "testicular", "sperm"]),
    ("bladder",     ["bladder", "urinary"]),
    ("adipose",     ["adipose", "adipocyt"]),
    ("stem_cell",   ["esc", "ipsc", "pluripotent", "organoid"]),
    ("embryo",      ["embryo", "gastrul", "zygote"]),
    ("spine",       ["spinal", "spine"]),
    ("tonsil",      ["tonsil"]),
    ("tumor",       ["tumor", "cancer", "carcinoma", "neoplas", "mel_"]),  # last-resort catch
]


def _infer_tissue_from_text(*texts) -> str | None:
    """Scan multiple text sources for tissue keywords. Return canonical tissue name."""
    joined = " ".join(str(t or "") for t in texts).lower()
    for canon, keywords in TISSUE_KEYWORDS:
        for kw in keywords:
            if kw in joined:
                return canon
    return None


def _slugify_tissue(t: str, *enrich_sources: str) -> str:
    """Canonicalize tissue: start from manifest 'tissue', fall back to keyword
    scan on enrichment sources (geo_source_name, description, geo_title)."""
    raw = str(t or "").lower().strip()
    # Manifest already had a usable value?
    if raw and raw not in ("other", "unknown", "mixed"):
        norm = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
        if norm:
            return norm
    # Enrich from text sources
    inferred = _infer_tissue_from_text(*enrich_sources)
    if inferred:
        return inferred
    return raw if raw else "other"


# ─────────────────────────────── Methods ─────────────────────────────────

METHODS_SCCCVGBEN_ENCODERS = [
    ("GAT",        "attention",   "Graph Attention Network (Veličković 2018)"),
    ("GATv2",      "attention",   "Dynamic attention Graph Attention v2 (Brody 2022) — scCCVGBen extension"),
    ("Transformer","attention",   "TransformerConv — Attention is All You Need graph variant (Shi 2020)"),
    ("SuperGAT",   "attention",   "Self-supervised edge prediction GAT (Kim 2020) — scCCVGBen extension"),
    ("GCN",        "message-pass","Graph Convolutional Network (Kipf 2017)"),
    ("SAGE",       "message-pass","GraphSAGE inductive (Hamilton 2017)"),
    ("Graph",      "message-pass","GraphConv — general message-passing variant"),
    ("Cheb",       "message-pass","ChebNet — Chebyshev polynomial filters (Defferrard 2016)"),
    ("TAG",        "message-pass","Topology-Adaptive Graph Conv (Du 2017)"),
    ("ARMA",       "message-pass","ARMA filter Conv (Bianchi 2021)"),
    ("SG",         "message-pass","Simplified Graph Conv (Wu 2019)"),
    ("SSG",        "message-pass","Simple Spectral Graph Conv (Zhu 2021)"),
    ("GIN",        "message-pass","Graph Isomorphism Network (Xu 2019) — scCCVGBen extension"),
    ("EdgeConv",   "message-pass","Dynamic Edge Conv (Wang 2019) — scCCVGBen extension"),
]

METHODS_GRAPHS = [
    ("kNN_euclidean",     "Standard k-NN with Euclidean distance (k=15) — scCCVGBen benchmark default"),
    ("kNN_cosine",        "k-NN with cosine similarity — rewards direction, invariant to magnitude"),
    ("snn",               "Shared Nearest Neighbour — 2 cells connected if they share a fraction of neighbours"),
    ("mutual_knn",        "Mutual k-NN — only edges where both cells are in each other's k-NN list; stricter connectivity"),
    ("gaussian_threshold","Gaussian heat-kernel weights w=exp(-d²/(2σ²)); edges pruned at threshold 0.9"),
]

METHODS_BASELINES = [
    ("PCA",      "Linear PCA — sklearn.decomposition.PCA"),
    ("KPCA",     "Kernel PCA (RBF) — sklearn.decomposition.KernelPCA"),
    ("ICA",      "Independent Component Analysis (FastICA) — sklearn.decomposition.FastICA"),
    ("FA",       "Factor Analysis — sklearn.decomposition.FactorAnalysis"),
    ("NMF",      "Non-negative Matrix Factorisation — sklearn.decomposition.NMF"),
    ("TSVD",     "Truncated SVD — sklearn.decomposition.TruncatedSVD"),
    ("DICL",     "Dictionary Learning — sklearn.decomposition.DictionaryLearning"),
    ("scVI",     "Single-cell Variational Inference — Lopez 2018"),
    ("DIP",      "DIP-VAE disentangled autoencoder — Kumar 2017"),
    ("INFO",     "InfoVAE — Zhao 2017"),
    ("TC",       "β-TCVAE — Chen 2018"),
    ("highBeta", "Hyper-parameterised VAE with high β (β=100)"),
    ("scCCVGBen",   "Core scCCVGBen reference row; encoder and graph-axis variants are labelled separately"),
]


def build_methods() -> dict:
    def _card(name, family, desc):
        return {"name": name, "family": family, "description": desc}
    return {
        "scCCVGBen_encoders": [_card(n, f, d) for n, f, d in METHODS_SCCCVGBEN_ENCODERS],
        "graph_constructions": [_card(n, "graph", d) for n, d in METHODS_GRAPHS],
        "baselines":          [_card(n, "baseline", d) for n, d in METHODS_BASELINES],
    }


# ─────────────────────────────── Metrics ─────────────────────────────────

METRICS_CLUSTER = [
    ("ASW",  "Average Silhouette Width",        "sklearn.metrics.silhouette_score",      "Higher is better"),
    ("DAV",  "Davies–Bouldin Index",             "sklearn.metrics.davies_bouldin_score",   "Lower is better"),
    ("CAL",  "Calinski–Harabasz Index",          "sklearn.metrics.calinski_harabasz_score","Higher is better"),
    # Removed legacy label-agreement and sparse-correlation entries on
    # 2026-04-25 — see scccvgben.training.metrics docstring.
]

METRICS_DRE = [
    ("distance_correlation_umap","Spearman distance corr (latent vs UMAP)",    "DRE.evaluate_dimensionality_reduction"),
    ("Q_local_umap",             "Coranking Q_NX local average over the selected neighbourhood range",  "DRE Lee & Verleysen 2009"),
    ("Q_global_umap",            "Coranking Q_NX global average",               "DRE"),
    ("K_max_umap",               "Argmax of Q_NX(k) — optimal neighbourhood scale", "DRE"),
    ("overall_quality_umap",     "Weighted composite of Q_local + Q_global",    "DRE"),
    ("distance_correlation_tsne","Spearman dist corr (latent vs tSNE)",          "DRE"),
    ("Q_local_tsne",             "Coranking Q_NX local (tSNE)",                 "DRE"),
    ("Q_global_tsne",            "Coranking Q_NX global (tSNE)",                "DRE"),
    ("K_max_tsne",               "Argmax Q_NX(k) in tSNE",                       "DRE"),
    ("overall_quality_tsne",     "Weighted composite (tSNE)",                    "DRE"),
]

METRICS_LSE = [
    ("manifold_dimensionality_intrin","Intrinsic manifold dimensionality score",   "LSE.SingleCellLatentSpaceEvaluator"),
    ("spectral_decay_rate_intrin",    "PCA eigenvalue decay rate",                  "LSE"),
    ("participation_ratio_intrin",    "Effective latent dim (1/Σ w_i² when Σ w_i=1)","LSE"),
    ("anisotropy_score_intrin",       "Covariance eigenvalue anisotropy",           "LSE"),
    ("trajectory_directionality_intrin","Primary developmental axis strength",     "LSE"),
    ("noise_resilience_intrin",       "Perturbation robustness score",              "LSE"),
    ("core_quality_intrin",           "Mean of 4 core manifold metrics",            "LSE"),
    ("overall_quality_intrin",        "Weighted composite (trajectory-aware)",       "LSE"),
    ("data_type_intrin",              "Auto-classified: 'trajectory' or 'steady_state'", "LSE"),
    ("interpretation_intrin",         "Structured dict: quality_level, strengths, weaknesses, recommendations", "LSE"),
]

PUBLICATION_EXCLUDED_METRICS = {
    "core_quality_intrin",
    # These LSE outputs are metadata annotations rather than scalar benchmark
    # metrics, so they are deliberately not counted or displayed as metrics.
    "data_type_intrin",
    "interpretation_intrin",
}


def build_metrics() -> dict:
    def _c(name, desc, src, note=""):
        d = {"name": name, "description": desc, "source": src}
        if note:
            d["note"] = note
        return d
    def _shown(rows):
        return [row for row in rows if row[0] not in PUBLICATION_EXCLUDED_METRICS]
    return {
        "clustering": [_c(n, d, s, note) for n, d, s, note in _shown(METRICS_CLUSTER)],
        "dre":        [_c(n, d, s) for n, d, s in _shown(METRICS_DRE)],
        "lse":        [_c(n, d, s) for n, d, s in _shown(METRICS_LSE)],
    }


# ─────────────────────────────── Summary ─────────────────────────────────

def build_summary(datasets: list[dict]) -> dict:
    df = pd.DataFrame(datasets)
    tissue_counts = df["tissue"].value_counts().to_dict()
    species_counts = df["species"].value_counts().to_dict()
    modality_counts = df["modality"].value_counts().to_dict()
    cross = df.groupby(["species","modality"]).size().reset_index(name="count")
    cross_list = cross.to_dict("records")

    cell_count = df["cell_count"]
    positive_cell_count = cell_count[cell_count > 0]
    # Cell-count bins for the skewed size distribution.
    bins = [0, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 5_000_000]
    labels = ["<1k", "1–3k", "3–10k", "10–30k", "30–100k", "100–300k", "300k–1M", ">1M"]
    hist = pd.cut(positive_cell_count, bins=bins, labels=labels, right=False).value_counts().sort_index()
    cell_hist = [{"bin": str(k), "count": int(v)} for k, v in hist.items()]

    # Submission year timeline.
    def _year(s):
        s = str(s or "").strip()
        m = re.search(r"\b(19|20)\d{2}\b", s)
        return int(m.group(0)) if m else None
    years = pd.Series([_year(s) for s in df["submission_date"]]).dropna().astype(int)
    year_hist = years.value_counts().sort_index()
    timeline = [{"year": int(y), "count": int(c)} for y, c in year_hist.items()]

    # Tissue × modality counts.
    tissue_modality = (
        df.groupby(["tissue", "modality"]).size().reset_index(name="count")
    )
    tissue_modality_list = tissue_modality.to_dict("records")

    # Largest PubMed-linked studies by cell count.
    with_pubmed = df[df["pubmed_id"].astype(str).str.strip() != ""]
    # Public summary uses sanitised public id only — filename_key is internal.
    cols = [c for c in ("id","gse_extract","GSE","pubmed_id","cell_count","species","modality")
            if c in with_pubmed.columns]
    pubmed_top = (
        with_pubmed.sort_values("cell_count", ascending=False)
        .head(15)[cols]
        .to_dict("records")
    )

    return {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "total_datasets": int(len(df)),
        "restricted_datasets": int((df.get("release_status", "") == "restricted").sum())
        if "release_status" in df else 0,
        "modality": modality_counts,
        "species": species_counts,
        "tissue_top10": dict(sorted(tissue_counts.items(), key=lambda x: -x[1])[:10]),
        "species_modality": cross_list,
        "tissue_modality": tissue_modality_list,
        "cell_count_range": {
            "min": int(positive_cell_count.min()) if len(positive_cell_count) else 0,
            "median": int(positive_cell_count.median()) if len(positive_cell_count) else 0,
            "max": int(positive_cell_count.max()) if len(positive_cell_count) else 0,
        },
        "cell_count_missing": int((cell_count <= 0).sum()),
        "cell_count_hist": cell_hist,
        "submission_year_timeline": timeline,
        "pubmed_top15": pubmed_top,
        "methods_total": 14 + 5 + 13,
        "metrics_total": 20,
    }


# ─────────────────────── Pages: one per record ───────────────────────────
# A page file only gives the record its address and its place; the layouts in
# site/layouts read the facts from site/data by the title.

RECORD_PAGE = """---
title: "{title}"
weight: {weight}
---
"""


def _write_pages(section: str, pages: list[tuple[str, str]]) -> int:
    """Write (file name, title) pairs as the pages of one section, keeping its _index.md."""
    out_dir = CONTENT_OUT / section
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in out_dir.glob("*.md"):
        if p.name != "_index.md":
            p.unlink()
    for i, (stem, title) in enumerate(pages):
        (out_dir / f"{stem}.md").write_text(
            RECORD_PAGE.format(title=title, weight=100 + i), encoding="utf-8"
        )
    return len(pages)


def write_dataset_pages(datasets: list[dict]) -> int:
    # Public id only (typically the GSE accession); ``filename_key`` is not
    # present in the records produced by ``build_datasets``.
    ids = [d.get("id") or d.get("GSE") for d in datasets]
    return _write_pages("datasets", [(_slugify_filename(i), i) for i in ids if i])


def _accession_url(accession: str) -> str:
    """Public page of a GEO series or sample, or of an ENA project; empty for anything else."""
    if re.fullmatch(r"GS[EM]\d+", accession or ""):
        return f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={accession}"
    if re.fullmatch(r"PRJ[A-Z]{2}\d+", accession or ""):
        return f"https://www.ebi.ac.uk/ena/browser/view/{accession}"
    return ""


def _slugify_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", name).strip("_")


def _slug_lower(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def write_method_pages(methods: dict) -> int:
    return _write_pages("methods", [(_slug_lower(m["name"]), m["name"]) for items in methods.values() for m in items])


def write_metric_pages(metrics: dict) -> int:
    return _write_pages("metrics", [(_slug_lower(m["name"]), m["name"]) for items in metrics.values() for m in items])


# ───────────────────────────────── Main ──────────────────────────────────

def main() -> None:
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    CONTENT_OUT.mkdir(parents=True, exist_ok=True)

    print("→ Building datasets.json ...")
    datasets = build_datasets()
    _dump_json_dual(datasets, "datasets")
    print(f"  wrote {len(datasets)} datasets → data/ and static/")

    print("→ Building methods.json ...")
    methods = build_methods()
    _dump_json_dual(methods, "methods")
    n_methods = sum(len(v) for v in methods.values())
    print(f"  wrote {n_methods} methods")

    print("→ Building metrics.json ...")
    metrics = build_metrics()
    _dump_json_dual(metrics, "metrics")
    n_metrics = sum(len(v) for v in metrics.values())
    print(f"  wrote {n_metrics} metrics")

    print("→ Building summary.json ...")
    summary = build_summary(datasets)
    _dump_json_dual(summary, "summary")
    print("  wrote summary")

    print("→ Writing per-dataset pages ...")
    n = write_dataset_pages(datasets)
    print(f"  wrote {n} dataset pages → {CONTENT_OUT / 'datasets'}")

    print("→ Writing per-method pages ...")
    n = write_method_pages(methods)
    print(f"  wrote {n} method pages → {CONTENT_OUT / 'methods'}")

    print("→ Writing per-metric pages ...")
    n = write_metric_pages(metrics)
    print(f"  wrote {n} metric pages → {CONTENT_OUT / 'metrics'}")

    print("\n✓ Site data build complete.")


if __name__ == "__main__":
    main()
