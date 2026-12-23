# scCCVGBen cards

The site <https://peterponyu.github.io/scccvgben-next/>: the 200 data sets of the benchmark as marks that regroup, with the
methods and the metrics in the same way. The Hugo site in `../site` shows the same records as a reference book.

```bash
npm ci
npm run dev                  # http://localhost:3000, builds again when a page is opened
npm run build                # writes out/
npm run lint                 # type check of the JavaScript
npm run check:metadata       # after a build: every record has its page and its line in the sitemap
```

`NEXT_PUBLIC_BASE_PATH=/scccvgben-next npm run build` gives the build for GitHub Pages. The repository
[scccvgben-next](https://github.com/PeterPonyu/scccvgben-next) checks out this folder at an approved commit and publishes `out/`.

## Where things are

- `build.mjs` writes the pages; it needs Node 20 and no other package.
- `src/data.mjs` reads the records from `../site/data`, which `../scripts/build_site_data.py` writes for both sites.
- `src/pages.mjs` has the pages, `src/figure.mjs` Supplementary Figure S1.
- `src/client/` goes to the browser as it is: `field.js` (start page), `tiles.js` (methods, metrics), `list.js` (table of the data
  sets), `sites.js` (connected sites), `layout.js` (where the marks stand), `card.js`, `table.js`, `cards.css`.
- `../site/static/kit` (look, fonts, light and dark) and `../site/static/graphs.js` are shared with the Hugo site.
- `public/` holds the icon and the preview picture.
