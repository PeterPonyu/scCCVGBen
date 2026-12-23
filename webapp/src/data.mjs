/* The records, read from site/data. The atlas reads the same files; scripts/build_site_data.py writes them. */
import { readFileSync } from 'node:fs';

const read = (name) => JSON.parse(readFileSync(new URL(`../../site/data/${name}.json`, import.meta.url), 'utf8'));
export const labels = read('labels'), summary = read('summary');
const cap = (s) => s[0].toUpperCase() + s.slice(1).replaceAll('_', ' ');

export const num = (n) => n.toLocaleString('en-US');
/** the first words of a description: without what follows a dash and without a closing bracket */
export const brief = (s) => s.split(' — ')[0].replace(/\s+\([^)]*\)$/, '');
/** the address of a method or a metric in the atlas: kNN_euclidean is knn-euclidean there */
export const slug = (s) => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/-$/, '');

export const datasets = read('datasets').map((d) => ({
  ...d, square: d.modality === 'scATAC', assay: labels.modality[d.modality], organism: cap(d.species), cells: d.cell_count,
  place: (labels.tissue[d.tissue] || [cap(d.tissue)])[0], placeNote: (labels.tissue[d.tissue] || [])[1],
  year: (d.submission_date.match(/\d{4}/) || ['No date'])[0], title: d.geo_title || 'No online title recorded', papers: d.pubmed_id.match(/\d+/g) || [],
}));

/** from the largest number of cells to the smallest, then those without a number: the order of "next larger" and "next smaller" */
export const bySize = [...datasets].sort((a, b) => b.cells - a.cells || a.id.localeCompare(b.id, 'en', { numeric: true }));
export const known = bySize.filter((d) => d.cells);

const roles = { scCCVGBen_encoders: 'Encoder', graph_constructions: 'Graph construction', baselines: 'Baseline' };
const family = (g, m) => (g !== 'baselines' ? { attention: 'Attention', 'message-pass': 'Message passing', graph: 'Graph construction' }[m.family]
  : /sklearn/.test(m.description) ? 'From scikit-learn' : /VAE|Variational/.test(m.description) ? 'Variational autoencoder' : 'Reference row');
export const methods = Object.entries(read('methods')).flatMap(([g, list]) => list.map((m) => ({
  ...m, role: roles[g], roleNote: labels.groups[g][2], family: family(g, m), year: (m.description.match(/\b20\d\d\b/) || ['No year given'])[0],
  row: g === 'scCCVGBen_encoders' ? `scCCVGBen_${m.name}` : g === 'graph_constructions' ? `scCCVGBen_GAT_${m.name}` : m.name, rule: labels.rules[m.name],
})));

export const metrics = Object.entries(read('metrics')).flatMap(([g, list]) => list.map((m) => ({
  ...m, family: labels.metrics[g][0], familyNote: labels.metrics[g][1], direction: m.note || 'Not stated',
  space: /_umap$/.test(m.name) ? 'UMAP' : /_tsne$/.test(m.name) ? 't-SNE' : 'Latent space',
  twin: list.find((o) => o !== m && o.name.replace(/_(umap|tsne)$/, '') === m.name.replace(/_(umap|tsne)$/, ''))?.name,
})));
