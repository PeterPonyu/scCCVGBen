# scCCVGBen atlas

The source of <https://peterponyu.github.io/scCCVGBen/>, built with Hugo 0.124.1 (extended). The site has its own
layouts and no theme.

```bash
cd site
hugo server          # http://localhost:1313/scCCVGBen/
hugo --minify        # writes site/public/
```

## Data

The pages show four files, which `scripts/build_site_data.py` writes from the data tables of the repository:
`data/datasets.json`, `data/methods.json`, `data/metrics.json` and `data/summary.json`. The script also writes one short
page per record into `content/`. Run it after a change of the tables:

```bash
python scripts/build_site_data.py
```

`data/labels.json` is written by hand. It holds the printed names of tissues, groups and metric families and the plain
sentences about the five graph constructions. The cards site in `webapp/` reads the same files.

## Where things are

- `layouts/index.html`: the start page. `layouts/partials/graphs.html` with `static/graphs.js` is the drawing of the 60
  cells. Its five rules follow `scccvgben/graphs/construction.py`.
- `layouts/datasets/`, `layouts/methods/`, `layouts/metrics/`: the lists and the record pages.
- `static/kit/`: the look that several sites share (type, colours, buttons, tables). Change it only together with the other
  sites. `static/atlas.css` holds what only this site needs.
- `static/og.png`: the picture that is shown when the address is shared.

`.github/workflows/pages.yml` builds and publishes the site on every push to `main`. Two scripts on the pages come from the
address `/assets/chain/`, which belongs to <https://peterponyu.github.io/>; in a local preview they are missing and the
pages work without them.
