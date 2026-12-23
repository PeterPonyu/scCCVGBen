/* Supplementary Figure S1: six panels, drawn from the same data files as the pages. scripts/make_figure_supp_nextjs.py takes its picture at a width of 1100. */
import { html, raw, esc } from './html.mjs';
import { datasets, methods, metrics, summary, num } from './data.mjs';
import { low } from './client/card.js';

const count = (list, test) => list.filter(test).length;
const split = (test) => ({ rna: count(datasets, (d) => !d.square && test(d)), atac: count(datasets, (d) => d.square && test(d)) });

/* columns with the scRNA-seq part below and the scATAC-seq part on top; the numbers must be those of summary.json */
const edges = { '<1k': [1, 1e3], '1–3k': [1e3, 3e3], '3–10k': [3e3, 1e4], '10–30k': [1e4, 3e4], '30–100k': [3e4, 1e5], '100–300k': [1e5, 3e5], '300k–1M': [3e5, 1e6], '>1M': [1e6, Infinity] };
const cells = summary.cell_count_hist.filter((b) => b.count).map((b) => ({ label: b.bin, edge: b.bin.startsWith('300k') ? '' : `${edges[b.bin][1] / 1e3}`, total: b.count, ...split((d) => d.cells >= edges[b.bin][0] && d.cells < edges[b.bin][1]) }));
const years = summary.submission_year_timeline.map((y) => ({ label: String(y.year), total: y.count, ...split((d) => d.year === String(y.year)) }));
const tissues = Object.entries(summary.tissue_top10).slice(0, 8).map(([t, n]) => ({ label: datasets.find((d) => d.tissue === t).place, total: n, ...split((d) => d.tissue === t) }));
const organisms = Object.entries(summary.species).map(([s, n]) => ({ label: datasets.find((d) => d.species === s).organism, total: n, ...split((d) => d.species === s) }));
for (const b of [...cells, ...years, ...tissues, ...organisms]) if (b.rna + b.atac !== b.total) throw new Error(`summary.json and datasets.json disagree: ${b.label} has ${b.total} and ${b.rna + b.atac}`);

function columns(list, label) {
  const W = 232, H = 142, top = Math.max(...list.map((b) => b.total)), step = W / list.length, w = step * 0.78, foot = H - 20, y = (n) => (n / top) * (foot - 18);
  return html`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${label}: ${list.map((b) => `${b.label} ${b.total}`).join(', ')}">${raw(list.map((b, i) => {
    const x = (i + 0.11) * step, r = y(b.rna), a = y(b.atac), end = (i + 1) * step;
    return `<rect class="is-rna" x="${x.toFixed(1)}" y="${(foot - r).toFixed(1)}" width="${w.toFixed(1)}" height="${r.toFixed(1)}"/><rect class="is-atac" x="${x.toFixed(1)}" y="${(foot - r - a).toFixed(1)}" width="${w.toFixed(1)}" height="${a.toFixed(1)}"/><text x="${(x + w / 2).toFixed(1)}" y="${(foot - r - a - 5).toFixed(1)}">${b.total}</text>${b.edge === undefined ? i % 2 ? '' : `<text class="is-soft" x="${(x + w / 2).toFixed(1)}" y="${H - 4}">${esc(b.label)}</text>` : b.edge && `<path d="M${end.toFixed(1)} ${foot}v5"/><text class="is-soft" x="${end.toFixed(1)}" y="${H - 1}">${b.edge}</text>`}`;
  }).join(''))}<path d="M0 ${foot + 0.5}H${W}"/></svg>`;
}
const rows = (list) => { const top = Math.max(...list.map((b) => b.total)), w = (n) => `${((100 * n) / top).toFixed(1)}%`; return html`<dl class="c-rows">${list.map((b) => html`<div><dt>${b.label}</dt><dd><i style="width:${w(b.rna)}"></i><i class="is-atac" style="width:${w(b.atac)}"></i>${b.total}</dd></div>`)}</dl>`; };
const wells = () => { const list = [...datasets.filter((d) => !d.square), ...datasets.filter((d) => d.square)], none = (d) => (d.release_status === 'restricted' ? ' class="is-none"' : ''); return html`<svg class="c-wells" viewBox="0 0 400 200" role="img" aria-label="200 records: 100 scRNA-seq, 100 scATAC-seq, 6 of them without a public accession">${raw(list.map((d, i) => { const x = (i % 20) * 20 + 10, y = Math.floor(i / 20) * 20 + 10; return d.square ? `<rect${none(d)} x="${x - 7}" y="${y - 7}" width="14" height="14" rx="3"/>` : `<circle${none(d)} cx="${x}" cy="${y}" r="7.8"/>`; }).join(''))}</svg>`; };
const units = (list) => html`<dl class="c-units">${list.map(([name, n, note]) => html`<div><dt><b>${n}</b><span>${name}</span></dt><dd><span aria-hidden="true">${Array.from({ length: n }, () => raw('<i></i>'))}</span><small>${note}</small></dd></div>`)}</dl>`;

export function figure({ to, HOME, PORTAL, card, well }) {
  const panel = (letter, title, body, kind = 'data') => html`<section data-kind="${kind}"><h2><b>${letter}</b> ${title}</h2>${body}</section>`;
  const one = datasets.find((d) => d.id === 'GSE115571'), role = (r) => count(methods, (m) => m.role === r), family = (f) => count(metrics, (m) => m.family === f), open = datasets.filter((d) => d.release_status !== 'restricted');
  const facts = [['Accession', esc(one.GSE)], ['Assay', `sc${one.assay}-seq`], ['Organism', esc(one.organism)], ['Tissue', esc(one.place)], ['Cells', num(one.cells)], ['Submitted', esc(one.submission_date)]];
  return html`<div class="f-wrap c-figure">
<div class="c-top"><h1>Online benchmark resource</h1><p class="f-lead"><b>Supplementary Figure S1.</b> Six panels that sum up this site, drawn from the same data files as its pages.</p></div>
<div class="c-six">
${panel('A', 'Records', html`${wells()}<p class="c-key"><span><i class="f-well"></i>${summary.modality.scRNA} scRNA-seq</span><span data-kind="simulated"><i class="f-well is-square"></i>${summary.modality.scATAC} scATAC-seq</span><span data-kind="simulated"><i class="f-well is-square is-open"></i>${summary.restricted_datasets} without a public accession</span></p>
<p>This figure, the site and the supplementary table are built from one list of ${datasets.length} records. A record with a public accession links to GEO or ENA; the other ${summary.restricted_datasets} give assay, organism, tissue and number of cells.</p>`)}
${panel('B', 'Cohort', html`<div class="c-charts"><figure><figcaption>Number of cells, in thousands</figcaption>${columns(cells, 'Number of cells')}</figure><figure><figcaption>Year of submission</figcaption>${columns(years, 'Year of submission')}</figure><figure><figcaption>Tissue, top eight</figcaption>${rows(tissues)}</figure><figure><figcaption>Organism</figcaption>${rows(organisms)}</figure></div><p class="f-small">${summary.cell_count_missing} records have no number of cells and ${datasets.length - years.reduce((n, y) => n + y.total, 0)} no date.</p>`)}
${panel('C', 'Data set browser', html`<table class="f-table"><thead><tr><th scope="col">Record</th><th scope="col">Assay</th><th scope="col">Organism</th><th scope="col">Tissue</th><th scope="col" class="is-num">Cells</th></tr></thead><tbody>${open.slice(0, 5).map((d) => html`<tr><td class="is-id">${well(d.square)}<a href="${to(`datasets/${d.id}/`)}">${d.id}</a></td><td>${d.assay}</td><td>${d.organism}</td><td>${d.place}</td><td class="is-num">${num(d.cells)}</td></tr>`)}</tbody></table>
<p>The first five of ${datasets.length} records. The <a class="f-link" href="${to('')}">start page</a> shows all of them as marks that regroup, and the <a class="f-link" href="${to('datasets/')}">table</a> can be sorted by every column.</p>`)}
${panel('D', 'One record', raw(card({ kind: 'data', square: one.square, name: one.id, lead: one.title, facts, links: [] }, 3)))}
${panel('E', 'Methods and metrics', html`${units([['encoders', role('Encoder'), 'attention and message passing'], ['graph constructions', role('Graph construction'), 'rules that join the cells'], ['baselines', role('Baseline'), 'other ways to a latent space']])}<div data-kind="metrics">${units(['Clustering', 'Two-dimensional view', 'Shape of the latent space'].map((f) => [`metrics: ${low(f)}`, family(f), { Clustering: 'compact, well separated clusters', 'Two-dimensional view': 'UMAP and t-SNE against the latent space', 'Shape of the latent space': 'the latent space itself' }[f]]))}</div>`, 'methods')}
${panel('F', 'Connected sites', html`<ol class="c-chain"><li><b><a class="f-link" href="${HOME}">Homepage</a></b> Papers, software and one index of all data sets, metrics and methods.</li><li><b><a class="f-link" href="${PORTAL}">SCPortal</a></b> Links the data sets, metrics and models of all benchmark sites.</li><li><b><a class="f-link" href="${to('')}">scCCVGBen</a></b> Searchable data cards, methods and metrics of this benchmark.</li></ol>`, 'code')}
</div></div>`;
}
