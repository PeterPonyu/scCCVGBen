import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HOMEPAGE = "https://peterponyu.github.io/"
SCPORTAL = "https://peterponyu.github.io/scportal/"
AUTOSELECT = "https://peterponyu.github.io/scportal/autoselect/"
ATLAS = "https://peterponyu.github.io/scCCVGBen/"
COMPANION = "https://peterponyu.github.io/scccvgben-next/"

# what each of the two public sites is written from
SOURCES = {
    "atlas": ["site/config.toml", "site/content/about.md", *sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "site/layouts").rglob("*.html"))],
    "cards": sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "webapp/src").rglob("*.*js")),
}


def read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def data(name: str):
    return json.loads(read(f"site/data/{name}.json"))


def test_source_surfaces_close_the_public_series_graph():
    for site, paths in SOURCES.items():
        texts = [read(path) for path in paths]
        all_text = "\n".join(texts)
        for url in (HOMEPAGE, SCPORTAL, AUTOSELECT, ATLAS, COMPANION):
            assert url in all_text, f"the {site} site is missing the public link {url}"
        for path, text in zip(paths, texts):
            assert not re.search(r"(?:localhost|127\.0\.0\.1|file:/|/home/)", text, re.IGNORECASE), path
            assert not re.search(
                r"github\.com/[^/]+/[^\s\"']+/(?:\.git/)?(?:secrets|private)",
                text,
                re.IGNORECASE,
            ), path


def test_public_surface_urls_keep_one_trailing_slash():
    for url in (HOMEPAGE, SCPORTAL, AUTOSELECT, ATLAS, COMPANION):
        assert url.endswith("/")
        assert not url.endswith("//")


def test_every_record_has_a_page_on_both_sites():
    """The cards site makes its pages from the same files; it links to the atlas by these names."""
    names = {"datasets": [d["id"] for d in data("datasets")]}
    for section in ("methods", "metrics"):
        names[section] = [m["name"] for group in data(section).values() for m in group]
    assert {section: len(list_) for section, list_ in names.items()} == {"datasets": 200, "methods": 32, "metrics": 20}
    for section, list_ in names.items():
        pages = {p.stem.lower() for p in (ROOT / "site/content" / section).glob("*.md")} - {"_index"}
        slugs = {name.lower() if section == "datasets" else re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") for name in list_}
        assert slugs == pages, section


def test_restricted_records_name_no_accession():
    restricted = [d for d in data("datasets") if d["release_status"] == "restricted"]
    assert len(restricted) == data("summary")["restricted_datasets"] == 6
    for d in restricted:
        assert (d["GSE"], d["geo_url"], d["pubmed_id"], d["submission_date"]) == ("restricted", "", "", ""), d["id"]
