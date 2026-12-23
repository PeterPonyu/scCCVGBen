/* The pages of the cards site. Each function returns { path, html }; build.mjs writes them. */
import { html, raw, esc } from './html.mjs';
import { datasets, bySize, known, methods, metrics, labels, summary, brief, num, slug } from './data.mjs';
import { card, low, sample } from './client/card.js';
import { mark, heap } from './client/layout.js';
import { figure } from './figure.mjs';

export const SITE = 'https://peterponyu.github.io/scccvgben-next/';
const base = process.env.NEXT_PUBLIC_BASE_PATH || '';
const to = (path) => `${base}/${path}`;
const HOME = 'https://peterponyu.github.io/', ATLAS = 'https://peterponyu.github.io/scCCVGBen/', PORTAL = 'https://peterponyu.github.io/scportal/', AUTOSELECT = 'https://peterponyu.github.io/scportal/autoselect/';
const CODE = 'https://github.com/PeterPonyu/scCCVGBen', PUBLISH = 'https://github.com/PeterPonyu/scccvgben-next', DOI = 'https://doi.org/10.3389/fgene.2026.1822168', DATE = '28 April 2026';
const cut = (s, n = 157) => (s.length <= n ? s : `${s.slice(0, n - 1).replace(/\s+\S*$/, '')}…`);

/* ---- the frame */
const nav = [['datasets/', 'Data sets', 'data'], ['methods/', 'Methods', 'methods'], ['metrics/', 'Metrics', 'metrics'], ['resource-integration/', 'Sites', 'code']];
function page({ path, title, text, body, scripts = [], home = false, lost = false, kind = 'data' }) {
  const name = home ? title : `${title} · scCCVGBen cards`, address = SITE + path, about = cut(text);
  const here = (p) => (path === p ? raw(' aria-current="page"') : path.startsWith(p) ? raw(' aria-current="true"') : '');
  return { path, html: String(html`<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<script src="${to('kit/theme.js')}"></script>
<script>document.documentElement.classList.add('js')</script>
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>${name}</title>
<meta name="description" content="${about}">
<meta name="robots" content="${lost ? 'noindex' : 'index, follow'}">
${!lost && html`<link rel="canonical" href="${address}">
<meta property="og:url" content="${address}">
`}<meta property="og:type" content="website">
<meta property="og:site_name" content="scCCVGBen cards">
<meta property="og:title" content="${name}">
<meta property="og:description" content="${about}">
<meta property="og:image" content="${SITE}og.png">
<meta property="og:image:alt" content="200 data sets as marks, grouped by tissue">
<meta name="twitter:card" content="summary_large_image">
<meta name="theme-color" content="#ffffff" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#0d1116" media="(prefers-color-scheme: dark)">
<link rel="icon" href="${to('mark.svg')}" type="image/svg+xml">
<link rel="preload" href="${to('kit/fonts/atkinson-hyperlegible-latin-400-normal.woff2')}" as="font" type="font/woff2" crossorigin>
<link rel="preload" href="${to('kit/fonts/atkinson-hyperlegible-latin-700-normal.woff2')}" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="${to('kit/family.css')}">
<link rel="stylesheet" href="${to('cards.css')}">
${scripts.map((s) => html`<script ${raw(s.endsWith('.js') && s.startsWith('/') ? 'defer' : 'type="module"')} src="${s.startsWith('/') ? s : to(s)}"></script>
`)}<script src="/assets/chain/chain.js" defer></script>
</head>
<body class="f-page" data-atlas="${ATLAS}">
<a class="f-skip" href="#main">Skip to the content</a>
<header class="f-head"><div class="f-wrap">
  <a class="f-brand" href="${to('')}"><img src="${to('mark.svg')}" alt="" width="30" height="30">scCCVGBen cards</a>
  <nav class="f-nav" aria-label="Site">${nav.map(([p, t, k]) => html`<a href="${to(p)}" data-kind="${k}"${here(p)}>${t}</a>`)}<a href="${ATLAS}">Atlas</a></nav>
  <button class="f-theme" type="button" data-theme-toggle aria-label="Light or dark"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="12" cy="12" r="8.5"/><path d="M12 3.5a8.5 8.5 0 0 1 0 17z" fill="currentColor"/></svg></button>
</div></header>
<main id="main" data-kind="${kind}">
${body}
</main>
<footer class="f-foot"><div class="f-wrap">
  <a href="${HOME}">Zeyu Fu</a><a href="${DOI}">Article: ${DOI.slice(8)}</a><a href="${CODE}">Code on GitHub</a><a href="${PUBLISH}">Publishing repository</a><a href="${CODE}/blob/main/LICENSE">MIT licence</a><a href="${to('supplementary-figure/')}">Supplementary Figure S1</a><a href="${ATLAS}">The same records as a book</a><a href="${to('earlier/')}">Earlier version of this site</a><span>Data of ${DATE}</span>
</div></footer>
</body>
</html>
`) };
}

/* ---- parts */
const lens = raw('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m15.5 15.5 5 5"/></svg>');
const search = (hint, label) => html`<div class="f-search">${lens}<input type="search" data-find placeholder="${hint}" aria-label="${label}" autocomplete="off"></div>`;
const group = (list) => html`<div class="c-by"><span id="by">Group by</span><div class="f-seg" role="group" aria-labelledby="by">${list.map(([key, text], i) => html`<button type="button" data-by="${key}" aria-pressed="${String(i === 0)}">${text}</button>`)}</div></div>`;
const well = (square) => raw(square ? '<span class="f-tag" data-kind="simulated"><i class="f-well is-square"></i></span>' : '<span class="f-tag"><i class="f-well"></i></span>');
const breaks = (s) => raw(esc(s).replaceAll('_', '_<wbr>'));
const pubmed = (d) => d.papers.map((p, i) => html`${i ? ', ' : ''}<a href="https://pubmed.ncbi.nlm.nih.gov/${p}/">${p}</a>`);
const day = (d) => (d.submission_date ? new Date(`${d.submission_date} UTC`).toISOString().slice(0, 10).replaceAll('-', '') : -1);

/** the table of all data sets; the start page reads its marks from it */
const heads = [['Record', 1], ['Title, and the source name in GEO', 1], ['Assay', 1], ['Organism', 1], ['Tissue', 1], ['Cells', 1, 'is-num'], ['Submitted', 1, 'is-num'], ['PubMed', 0]];
const dataTable = () => html`<div class="c-list" data-kind="data"><table class="f-table"><thead><tr>${heads.map(([t, sort, cls = '']) => html`<th scope="col" class="${cls}"${raw(t === 'Cells' ? ' aria-sort="descending"' : '')}>${sort ? html`<button type="button">${t}</button>` : t}</th>`)}</tr></thead><tbody>
${bySize.map((d) => html`<tr id="${d.id}" data-a="${d.assay}" data-o="${d.organism}" data-t="${d.place}" data-n="${d.cells}" data-y="${d.year}"${raw(d.geo_url ? ` data-geo="${esc(d.geo_url)}"` : '')}><td class="is-id">${well(d.square)}<a href="${to(`datasets/${d.id}/`)}">${d.id}</a></td><td class="is-main">${d.title}${d.source_name && html` <span>${d.source_name}</span>`}</td><td>${d.assay}</td><td>${d.organism}</td><td>${d.place}</td><td class="is-num" data-v="${d.cells || -1}">${d.cells ? num(d.cells) : '–'}</td><td class="is-num" data-v="${day(d)}">${d.submission_date || '–'}</td><td>${d.papers.length ? pubmed(d) : '–'}</td></tr>
`)}</tbody></table></div>`;

/* field.js sets --px, the side of a square that stands for one cell */
const key = html`<p class="c-key" aria-hidden="true"><span><i class="f-well"></i>scRNA-seq</span><span data-kind="simulated"><i class="f-well is-square"></i>scATAC-seq</span><span data-kind="simulated"><i class="f-well is-square is-open"></i>cells not reported</span><span class="c-scale">Area: ${[1000, 10000, 50000].map((n) => html`<i class="c-size" style="--s:${(1.1284 * Math.sqrt(n)).toFixed(1)}"></i>${num(n)}`)} cells</span></p>`;

/* ---- the start page */
const home = page({
  path: '', home: true, title: 'scCCVGBen cards: 200 single-cell data sets on one screen', scripts: ['field.js'],
  text: 'The 200 data sets of the scCCVGBen benchmark as marks that regroup by tissue, organism, assay and year or line up by number of cells.',
  body: html`<div class="f-wrap">
<div class="c-top"><h1>200 data sets on one screen</h1><p class="f-lead">Each mark is a data set of the scCCVGBen benchmark, and its area is the number of cells. Regroup the marks, line them up by size, and pick one to read its card.</p></div>
<div class="c-bar">${group([['tissue', 'Tissue'], ['organism', 'Organism'], ['assay', 'Assay'], ['year', 'Year'], ['cells', 'Number of cells']])}
${search('GEO number, title, tissue', 'Search the data sets')}
<div class="f-seg c-view" role="group" aria-label="View"><button type="button" data-view="marks" aria-pressed="true">Marks</button><button type="button" data-view="table" aria-pressed="false">Table</button></div>
<span class="c-count" aria-live="polite">200 data sets</span></div>
<section class="f-stage c-stage" aria-label="The data sets as marks"><div class="c-two"><div><div class="c-field"></div>${key}</div><div class="c-panel"></div></div></section>
${dataTable()}
</div>`,
});

/* ---- the table page */
const organisms = [...new Set(datasets.map((d) => d.organism))].map((o) => [o, datasets.filter((d) => d.organism === o).length]).sort((a, b) => b[1] - a[1]);
const orders = [['5d', 'Most cells first'], ['5', 'Fewest cells first'], ['0', 'Record'], ['1', 'Title'], ['2', 'Assay'], ['3', 'Organism'], ['4', 'Tissue'], ['6d', 'Newest first'], ['6', 'Oldest first']];
const list = page({
  path: 'datasets/', title: 'Data sets', scripts: ['list.js', '/assets/chain/plate.js'],
  text: 'The 200 data sets of the scCCVGBen benchmark as a table to sort and filter: assay, organism, tissue, number of cells, date and PubMed number.',
  body: html`<div class="f-wrap">
<div class="f-head-block f-two"><div class="f-text"><h1>Data sets</h1><p class="f-lead">The 200 records of the benchmark as a table: 100 scRNA-seq and 100 scATAC-seq. Sort it by any column, or filter it; the plate follows.</p>
<p>Six scATAC-seq records have no public accession; they keep a neutral identifier. The same records <a href="${to('')}">as marks</a>, and <a href="${ATLAS}datasets/">by tissue in the atlas</a>.</p></div>
<well-plate site="cards"></well-plate></div>
<div class="c-bar">${search('GEO number, title, source or tissue', 'Search the data sets')}
<div class="f-seg" role="group" aria-label="Assay"><button type="button" data-assay="" aria-pressed="true">All</button><button type="button" data-assay="RNA" aria-pressed="false"><i class="f-well"></i>RNA</button><button type="button" data-assay="ATAC" aria-pressed="false" data-kind="simulated"><i class="f-well is-square"></i>ATAC</button></div>
<select class="f-select" data-organism aria-label="Organism"><option value="">Any organism</option>${organisms.map(([o, n]) => html`<option value="${o}">${o} (${n})</option>`)}</select>
<select class="f-select c-order" data-order data-first="5d" aria-label="Order">${orders.map(([v, t]) => html`<option value="${v}">${t}</option>`)}</select>
<span class="c-count" aria-live="polite"><b>200</b> data sets</span></div>
${dataTable()}
</div>`,
});

/* ---- one data set: its card, and the heap it lies in */
const more = (d) => { const n = known.filter((o) => o.cells > d.cells).length; return n ? `${n} of ${known.length} have more` : 'none has more'; };
function neighbours(d) {
  const by = (k) => datasets.filter((o) => o[k] === d[k]), tissue = by('place'), organism = by('organism'), assay = by('assay');
  if (tissue.length > 1) return { same: tissue, text: `${{ Unknown: 'Tissue unknown', Other: 'Other tissues' }[d.place] || d.place}, ${tissue.length} data sets` };
  if (organism.length > 1) return { same: organism, text: `The only one filed under ${low(d.place)}; here with the ${organism.length} ${low(d.organism)} data sets` };
  return { same: assay, text: `The only ${low(d.organism)} data set; here with all ${assay.length} from sc${d.assay}-seq` };
}
const heaps = new Map();
function pile(same) {
  const name = same.map((d) => d.id).join(); if (heaps.has(name)) return heaps.get(name);
  const at = (k, flat) => heap(same.map((d) => mark({ id: d.id, cells: d.cells, square: d.square, d }, k)), flat);
  let best = null; for (const flat of [1, 0.75]) { const h = at(0.3, flat), k = Math.min(0.66, 0.3 * Math.min(610 / h.width, 350 / h.height)); if (!best || k > best.k) best = { k, flat }; }
  heaps.set(name, at(best.k, best.flat)); return heaps.get(name);
}
function heapDrawing(d, { same, text }) {
  const h = pile(same), W = 640, H = Math.ceil(h.height) + 44, mid = W / 2 - (h.left + h.width / 2), y0 = H - 32, x = (m) => (mid + m.x).toFixed(1), y = (m) => (y0 - m.y).toFixed(1);
  const shape = (m, s, cls) => (m.square ? `<rect${cls} x="${(mid + m.x - s / 2).toFixed(1)}" y="${(y0 - m.y - s / 2).toFixed(1)}" width="${s.toFixed(1)}" height="${s.toFixed(1)}" rx="${(s * 0.22).toFixed(1)}"/>` : `<circle${cls} cx="${x(m)}" cy="${y(m)}" r="${(s / 2).toFixed(1)}"/>`);
  const count = (o) => (o.cells ? `${num(o.cells)} cells` : 'cells not reported'), say = (o) => `${o.id}, ${sample(o.organism, o.place)}, ${count(o)}`;
  const line = (o) => (['Unknown', 'Other'].includes(o.place) ? `${o.id}, ${low(o.organism)}, ${count(o)}` : say(o));   // under the drawing: one line on a phone
  return html`<section class="c-heap"><h2>${text}</h2><p>The area of a mark is its number of cells. Pick one to open its card.</p>
<svg viewBox="0 0 ${W} ${H}" role="group" aria-label="${text}">${raw(h.marks.map((m) => { const cls = ` class="${m.square ? 'is-atac' : ''}${m.cells ? '' : ' is-open'}"`; return m.id === d.id ? `<g aria-label="${esc(m.id)}, this record">${shape(m, m.s, cls)}${shape(m, m.s + 9, ' class="c-ring"')}</g>` : `<a href="${to(`datasets/${m.id}/`)}" aria-label="${esc(say(m.d))}">${shape(m, m.s, cls)}<text x="0" y="${H - 6}">${esc(line(m.d))}</text></a>`; }).join(''))}<path d="M0 ${y0 + 1.5}H${W}"/><text class="is-first" x="0" y="${H - 6}">${line(d)}</text></svg>
<p class="c-ways">See it on the start page by ${raw([['tissue', 'tissue', ', '], ['organism', 'organism', ', '], ['year', 'year', ' or '], ['cells', 'number of cells', '.']].map(([k, t, after]) => `<a class="f-link" href="${to('')}?${k === 'tissue' ? '' : `by=${k}&amp;`}id=${encodeURIComponent(d.id)}">${t}</a>${after}`).join(''))}</p></section>`;
}
const turn = (word, prev, next) => html`<nav class="c-turn" aria-label="Neighbours">${prev && html`<a rel="prev" href="${prev[1]}"><span>${word[0]}</span> <b>${breaks(prev[0])}</b></a>`}${next && html`<a rel="next" href="${next[1]}"><span>${word[1]}</span> <b>${breaks(next[0])}</b></a>`}</nav>`;
const path = (section, text, link, here) => html`<nav class="c-path" aria-label="Place on this site"><a href="${to(section)}">${text}</a><span aria-hidden="true">/</span><a href="${link}">${here}</a></nav>`;

const records = bySize.map((d, i) => {
  const facts = [['Accession', esc(d.GSE) + (d.geo_url ? '' : ' <small>no public accession</small>')], ['Assay', `sc${d.assay}-seq`], ['Organism', esc(d.organism)], ['Tissue', esc(d.place) + (d.placeNote ? ` <small>${esc(d.placeNote)}</small>` : '')],
    ['Cells', d.cells ? `${num(d.cells)} <small>${more(d)}</small>` : 'Not reported'], ['Submitted', esc(d.submission_date || '–')], ['PubMed', d.papers.length ? String(html`${pubmed(d)}`) : '–', true], ['Source name in GEO', esc(d.source_name || '–'), true]];
  if (d.description !== d.geo_title) facts.push(['Note in the benchmark list', esc(d.description), true]);
  const links = [['Atlas page', `${ATLAS}datasets/${d.id.toLowerCase()}/`]]; if (d.geo_url) links.unshift([`Open in ${d.geo_url.includes('ebi.ac.uk') ? 'ENA' : 'GEO'}`, d.geo_url, 'main']);
  const kin = neighbours(d), beside = (n) => bySize[n] && [bySize[n].id, to(`datasets/${bySize[n].id}/`)];
  return page({
    path: `datasets/${d.id}/`, title: `${d.id}, ${sample(d.organism, d.place)}`,
    text: `${d.organism}${sample(d.organism, d.place).slice(d.organism.length)}, sc${d.assay}-seq, ${d.cells ? `${num(d.cells)} cells` : 'number of cells not reported'}. ${d.geo_title || 'A data set of the scCCVGBen benchmark, with its accession and its neighbours.'}`,
    body: html`<div class="f-wrap c-rec">${path('datasets/', 'Data sets', `${to('datasets/')}?q=${encodeURIComponent(low(d.place))}`, d.place)}
<div class="f-stage c-stage"><div class="c-two is-rec">${raw(card({ kind: 'data', square: d.square, name: d.id, lead: d.title, facts, links }, 1))}${heapDrawing(d, kin)}</div></div>
${turn(['Next larger', 'Next smaller'], beside(i - 1), beside(i + 1))}</div>`,
  });
});

/* ---- methods and metrics: tiles */
const looks = { Encoder: 'is-full', 'Graph construction': 'is-line', Baseline: '', Clustering: 'is-full', 'Two-dimensional view': 'is-line', 'Shape of the latent space': '' };
const clause = (s) => brief(s).split(/ \(|; | w=/)[0];
/** `look` replaces the look of the role or family; `short` leaves the description out */
function tile(m, section, { look = looks[m.role || m.family], here = false, short = false } = {}) {
  const data = section === 'methods' ? html`data-role="${m.role}" data-family="${m.family}" data-year="${m.year}"` : html`data-family="${m.family}" data-space="${m.space}" data-direction="${m.direction}"`;
  return html`<a class="c-tile ${look}" id="${m.name}" href="${to(`${section}/${m.name}/`)}" ${data}${raw(here ? ' aria-current="page"' : '')}>${m.rule && html`<svg viewBox="0 0 100 100" data-mini="${m.name}" aria-hidden="true"></svg>`}<span><b>${breaks(m.name)}</b>${!short && html` <small>${clause(m.description)}</small>`}</span></a>`;
}
const grouped = (list, by, section) => [...new Set(list.map((m) => m[by]))].map((n) => { const g = list.filter((m) => m[by] === n); return html`<section class="c-group" style="--n:${g.length}"><h2>${n} <span>${g.length}</span></h2><div>${g.map((m) => tile(m, section))}</div></section>`; });

function tilesPage({ section, title, lead, by, list, rank, note, scripts = [], text, hint }) {
  return page({ path: `${section}/`, title, text, kind: section, scripts: ['tiles.js', ...scripts],
    body: html`<div class="f-wrap">
<div class="c-top"><h1>${list.length} ${section}</h1><p class="f-lead">${lead}</p></div>
<div class="c-bar">${group(by)}${search(hint, `Search the ${section}`)}<span class="c-count" aria-live="polite" data-all="${list.length} ${section}">${list.length} ${section}</span></div>
<section class="f-stage c-stage" aria-label="The ${section} as tiles"><div class="c-two"><div class="c-tiles" data-rank="${JSON.stringify(rank)}">${grouped(list, by[0][0], section)}</div><div class="c-panel" aria-live="polite">${note}</div></div></section>
</div>` });
}
const methodsPage = tilesPage({
  section: 'methods', title: 'Methods', list: methods, hint: 'GAT, scVI, scikit-learn …', scripts: ['graphs.js'],
  text: 'The 14 encoders, 5 graph constructions and 13 baselines of the scCCVGBen benchmark as tiles that regroup by role, family and year of the paper.',
  lead: html`14 encoders, 5 ways to build the cell graph and 13 baselines. Regroup them, and pick one to read its card. <a href="${ATLAS}methods/">The atlas</a> shows which encoder was run on which graph.`,
  by: [['role', 'Role'], ['family', 'Family'], ['year', 'Year of the paper']],
  rank: { role: ['Encoder', 'Graph construction', 'Baseline'], family: ['Attention', 'Message passing', 'Graph construction', 'From scikit-learn', 'Variational autoencoder', 'Reference row'], year: [] },
  note: html`<h2>Two sweeps and a comparison</h2><div class="c-sweeps"><svg viewBox="0 0 90 244" role="img" aria-label="A grid of 14 encoders by 5 graph constructions. One column and one row are filled.">${raw(Array.from({ length: 70 }, (_, i) => { const x = i % 5, y = Math.floor(i / 5); return `<rect x="${x * 18 + 1}" y="${y * 17.4 + 1}" width="15" height="14.4" rx="2.5"${x === 0 || y === 0 ? ' class="is-run"' : ''}/>`; }).join(''))}</svg><div><p><b>14 encoders</b> on one graph, k-NN Euclidean: the filled column.</p><p><b>5 graphs</b> with one encoder, GAT: the filled row.</p><p><b>13 baselines</b> give a latent embedding in their own way.</p></div></div><h2>What the families do</h2><dl class="c-family">${[['Attention', 'learns a weight for each neighbour'], ['Message passing', 'takes a sum, a mean or a maximum over the neighbours'], ['From scikit-learn', 'decomposes the data without a graph'], ['Variational autoencoder', 'learns a latent space without a graph']].map(([f, does]) => html`<div><dt>${f} <span>${methods.filter((m) => m.family === f).length}</span></dt><dd>${does}</dd></div>`)}</dl><p class="f-soft">Pick a tile to read its card.</p>`,
});
const metricsPage = tilesPage({
  section: 'metrics', title: 'Metrics', list: metrics, hint: 'ASW, UMAP, eigenvalue …',
  text: 'The 20 metrics of the scCCVGBen benchmark as tiles that regroup by family, by the space they are computed on and by direction.',
  lead: html`Three score the clusters, ten ask how well a UMAP or a t-SNE keeps the latent space, seven describe the latent space itself. Regroup them, and pick one to read its card.`,
  by: [['family', 'Family'], ['space', 'Space'], ['direction', 'Direction']],
  rank: { family: ['Clustering', 'Two-dimensional view', 'Shape of the latent space'], space: ['Latent space', 'UMAP', 't-SNE'], direction: ['Higher is better', 'Lower is better', 'Not stated'] },
  note: html`<h2>The same five, twice</h2><svg class="c-spaces" viewBox="0 0 316 176" role="img" aria-label="Ten metrics describe the latent space. Five compare it with its UMAP and the same five with its t-SNE."><path d="M96 88 250 38M96 88 250 138"/><circle cx="76" cy="88" r="62"/><circle cx="262" cy="38" r="36"/><circle cx="262" cy="138" r="36"/><text x="76" y="86"><tspan class="is-big">10</tspan><tspan x="76" dy="22">latent space</tspan></text><text x="262" y="43">UMAP</text><text x="262" y="143">t-SNE</text><g><circle cx="177" cy="61.7" r="15"/><circle cx="177" cy="114.3" r="15"/><text x="177" y="67.5" class="is-big">5</text><text x="177" y="120" class="is-big">5</text></g></svg><p>Distance correlation, Q local, Q global, K max and overall quality compare a two-dimensional view with the latent space, once for UMAP and once for t-SNE.</p><p>The data files state a direction for ASW, DAV and CAL.</p><p class="f-soft">Pick a tile to read its card.</p>`,
});

const one = { methods: 'method', metrics: 'metric' };
function tileRecord(section, list, i, { title, text, facts, extra = '', kin, heading, kinNote, short = false }) {
  const m = list[i], beside = (n) => list[n] && [list[n].name, to(`${section}/${list[n].name}/`)];
  return page({ path: `${section}/${m.name}/`, title, text, kind: section, scripts: m.rule ? ['graphs.js'] : [],
    body: html`<div class="f-wrap c-rec">${path(`${section}/`, section === 'methods' ? 'Methods' : 'Metrics', `${to(`${section}/`)}?by=family&id=${encodeURIComponent(m.name)}`, m.family)}
<div class="f-stage c-stage"><div class="c-two is-rec">${raw(card({ kind: section, name: m.name, lead: m.description, facts, extra, links: [['Atlas page', `${ATLAS}${section}/${slug(m.name)}/`]] }, 1))}
<section class="c-kin"><h2>${heading}</h2>${kinNote && html`<p>${kinNote}</p>`}<div>${kin.map((k) => tile(k, section, { here: k === m, short, look: k.rule ? 'is-line' : k.family === m.family ? 'is-full' : '' }))}</div></section></div></div>
${turn([`Previous ${one[section]}`, `Next ${one[section]}`], beside(i - 1), beside(i + 1))}</div>` });
}
const methodRecords = methods.map((m, i) => {
  const kin = methods.filter((o) => o.role === m.role), n = kin.filter((o) => o.family === m.family).length;
  return tileRecord('methods', methods, i, {
    title: `${m.name}, ${low(m.role)}`, text: `${m.role} in the scCCVGBen benchmark. ${m.description}. ${m.roleNote}`, kin, heading: `One of ${kin.length} ${low(m.role)}s`, kinNote: n < kin.length && n > 1 && `In full colour: the ${n} of the family “${low(m.family)}”.`,
    extra: m.rule ? `<div class="c-rule"><svg viewBox="0 0 100 100" data-mini="${m.name}" aria-hidden="true"></svg><p>${esc(m.rule)} <small>Drawing, not data: 60 made-up cells${m.name.includes('gaussian') ? '' : ', <i>k</i> = 5'}.</small></p></div>` : '',
    facts: [['Role', esc(m.role)], ...(m.family === m.role ? [] : [['Family', esc(m.family)]]), ['Row label in the result tables', `<code>${breaks(m.row)}</code>`, true], ['In the benchmark', esc(m.roleNote), true]],
  });
});
const metricRecords = metrics.map((m, i) => tileRecord('metrics', metrics, i, {
  title: `${m.name}, metric`, text: `Metric of the scCCVGBen benchmark. ${m.description}. ${m.familyNote}`, kin: metrics, short: true, heading: `One of ${metrics.length} metrics`, kinNote: `In full colour: the ${metrics.filter((o) => o.family === m.family).length} of the family “${low(m.family)}”.`,
  facts: [['Family', esc(m.family)], ['Space', esc(m.space)], ...(m.note ? [['Direction', esc(m.note)]] : []), ...(m.twin ? [[`The same for ${m.space === 'UMAP' ? 't-SNE' : 'UMAP'}`, `<a href="${to(`metrics/${m.twin}/`)}">${breaks(m.twin)}</a>`]] : []), ['Computed by', `<code>${esc(m.source).replaceAll('.', '.<wbr>').replaceAll('_', '_<wbr>')}</code>`, true], ['What the family measures', esc(m.familyNote), true]],
}));

/* ---- the other sites */
const sites = [['atlas', 'scCCVGBen atlas', 'scCCVGBen/', 'The same 200 records as a reference book.'], ['mccvae', 'MCCVAE portal', 'MCCVAE/', 'Data sets, models and metrics of the MCCVAE study.'], ['laior', 'LAIOR Benchmarks', 'liora-ui/', 'Data sets, models and metrics of the LAIOR study.'], ['iaode', 'iAODE', 'iAODE/', html`Studies and <a href="${HOME}iAODE/explorer/">simulated trajectories</a> of the iAODE study.`], ['gahib', 'GAHIB', 'gahib-site/', 'Data sets, methods and metrics of the GAHIB study.']];
const integration = page({
  path: 'resource-integration/', title: 'Connected sites', kind: 'code', scripts: ['sites.js'],
  text: 'How the scCCVGBen cards connect to the homepage, SCPortal, the atlas and the other benchmark sites, and which studies they share.',
  body: html`<div class="f-wrap c-connect">
<div class="c-top"><h1>How this site connects to the others</h1><p class="f-lead">The data sets, metrics and methods of scCCVGBen are also on the other public sites. The homepage and SCPortal lead here, and each data card names the other sites that show the same study.</p></div>
<section class="f-stage c-stage" data-kind="data"><h2>The same studies on the other sites</h2><p class="c-shared" hidden>One bar is one public study of this benchmark, in the same place in every row: scRNA-seq first, then scATAC-seq.</p>
<div class="f-tablebox"><table class="f-table c-sites"><thead><tr><th scope="col">Site</th><th scope="col" class="c-shared" hidden>Studies in common</th><th scope="col" class="is-num c-shared" hidden>Studies</th><th scope="col" class="is-num c-shared" hidden>Metrics</th><th scope="col" class="is-num c-shared" hidden>Methods</th></tr></thead><tbody>
${sites.map(([id, name, link, what]) => html`<tr data-site="${id}"><td><a href="${HOME}${link}">${name}</a><small>${what}</small></td><td class="c-bars c-shared" hidden></td><td class="is-num c-shared" data-n="data" hidden></td><td class="is-num c-shared" data-n="metrics" hidden></td><td class="is-num c-shared" data-n="methods" hidden></td></tr>
`)}</tbody></table></div><p class="f-cap c-shared" hidden>Counted from the index that all sites share. It lists a study by its GEO series, so several records of one series count once.</p></section>
<div class="c-threes">
<section data-kind="code"><h2>Where to start</h2><dl class="c-dl">
<div><dt><a href="${HOME}">Homepage</a></dt><dd>Papers, software, and <a href="${HOME}resources/">one index</a> that finds every page of a data set, a metric or a method.</dd></div>
<div><dt><a href="${PORTAL}">SCPortal</a></dt><dd>The <a href="${PORTAL}datasets/">data sets</a>, <a href="${PORTAL}benchmarks/">metrics</a> and models of all benchmark sites, with links to each site that shows them. <a href="${AUTOSELECT}">AutoSelect</a> goes from a question about the data to a method; its scores are examples.</dd></div>
<div><dt><a href="${to('')}">scCCVGBen</a></dt><dd>One card for each data set of this benchmark, with its methods and metrics.</dd></div></dl></section>
<section><h2>What this site holds</h2><dl class="c-dl is-count">
<div data-kind="data"><dt>${datasets.length}</dt><dd><a href="${to('datasets/')}">records</a></dd></div><div data-kind="methods"><dt>${methods.length}</dt><dd><a href="${to('methods/')}">methods</a></dd></div><div data-kind="metrics"><dt>${metrics.length}</dt><dd><a href="${to('metrics/')}">metrics</a></dd></div><div data-kind="data"><dt>${summary.restricted_datasets}</dt><dd><a href="${to('datasets/')}?q=restricted">records without a public accession</a></dd></div></dl></section>
</div></div>`,
});

const supplement = page({
  path: 'supplementary-figure/', title: 'Supplementary Figure S1', text: 'Supplementary Figure S1, online benchmark resource: records, cohort, data set browser, one record, methods, metrics and connected sites.',
  body: figure({ to, HOME, PORTAL, card, well }),
});

const missing = page({
  path: '404/', title: 'Page not found', text: 'This address has no page on the scCCVGBen cards site.', lost: true,
  body: html`<div class="f-wrap c-lost"><h1>This page does not exist</h1><p class="f-lead">The address may have a typing error, or the record has another name. All records are on <a href="${to('')}">one screen</a> and in <a href="${to('datasets/')}">one table</a>.</p></div>`,
});

export const pages = [home, list, ...records, methodsPage, ...methodRecords, metricsPage, ...metricRecords, integration, supplement];
export const lostPages = [missing, { ...missing, file: '404.html' }];
