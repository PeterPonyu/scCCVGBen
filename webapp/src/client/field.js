/* The start page: 200 marks that regroup. The table on the page is the only source: a row becomes a mark, and the card of a mark
   is made from its row. Grouping, search, picked record and view stand in the address: ?by=year&q=brain&id=GSE115571&view=table */
import { mark, shelves, lineUp } from './layout.js';
import { cardOfRow, low, sample } from './card.js';
import { table, words } from './table.js';

const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
const box = $('.c-field'), panel = $('.c-panel'), find = $('[data-find]'), count = $('.c-count'), list = table($('.c-list table'));
const num = (n) => n.toLocaleString('en-US'), sets = (n) => `${num(n)} data set${n === 1 ? '' : 's'}`;
/** one entry per row: @type {any[]} */
const all = list.rows.map(({ tr, text }) => { const d = tr.dataset; return { tr, text, id: tr.id, cells: +d.n, square: d.a === 'ATAC', assay: d.a, organism: d.o, tissue: d.t, year: d.y }; });
const byId = new Map(all.map((m) => [m.id, m])), total = all.reduce((n, m) => n + m.cells, 0);
let by = 'tissue', at = null, view = 'marks', now = null, wide = 0;

/* ---- the drawing */
const say = (m) => `${m.id}, ${m.assay}, ${sample(m.organism, m.tissue)}, ${m.cells ? `${num(m.cells)} cells` : 'number of cells not reported'}`;
const shape = (m, s, cls = '') => (m.square ? `<rect ${cls} x="${-s / 2}" y="${-s / 2}" width="${s}" height="${s}" rx="${s * 0.22}"/>` : `<circle ${cls} r="${s / 2}"/>`);
box.insertAdjacentHTML('afterbegin', `<svg role="listbox" tabindex="0"><g class="c-lines"></g><g class="c-marks">${all.map((m) => `<g id="m-${m.id}" role="option" aria-selected="false" aria-label="${say(m)}" class="c-mark${m.square ? ' is-atac' : ''}${m.cells ? '' : ' is-open'}"></g>`).join('')}</g><g class="c-ring" hidden></g></svg><p class="c-tip" hidden></p>`);
const svg = box.querySelector('svg'), lines = svg.querySelector('.c-lines'), ring = svg.querySelector('.c-ring'), tip = box.querySelector('.c-tip');
all.forEach((m) => { m.el = document.getElementById(`m-${m.id}`); });

const kept = {};
function arrange(kind, w) {
  return (kept[kind + w] ||= (() => {
    const k = Math.min(0.17, Math.max(0.098, 0.155 * Math.sqrt(w / 880))), marks = all.map((m) => mark({ id: m.id, cells: m.cells, square: m.square }, k));
    if (kind === 'cells') return { k, ...lineUp(marks, w) };
    const groups = new Map(); marks.forEach((m) => { const g = byId.get(m.id)[kind]; groups.set(g, [...(groups.get(g) || []), m]); });
    const order = [...groups].map(([name, marks]) => ({ name, marks })), years = kind === 'year';
    if (years) order.sort((a, b) => +(a.name === 'No date') - +(b.name === 'No date') || a.name.localeCompare(b.name));
    return { k, ...shelves(order, w, { inOrder: years }) };
  })());
}
function draw(move) {
  const w = Math.floor(box.clientWidth); if (!w) return;
  const next = arrange(by, w), resize = w !== wide; wide = w; now = next; $('.c-stage').style.setProperty('--px', next.k);
  svg.classList.toggle('is-still', !move || resize); svg.setAttribute('width', w); svg.style.height = `${Math.ceil(next.height)}px`;
  next.marks.forEach((p, i) => {
    const m = byId.get(p.id); m.p = p; m.order = i;
    if (resize || !m.el.firstChild) m.el.innerHTML = shape(m, p.s) + (p.s > 92 ? `<text y="-2">${m.id}</text><text y="16">${num(m.cells)}</text>` : '');
    m.el.style.transform = `translate(${p.x.toFixed(1)}px,${p.y.toFixed(1)}px)`; m.el.style.transitionDelay = `${(i % 12) * 9}ms`;
  });
  svg.setAttribute('aria-label', `200 data sets as marks, ${by === 'cells' ? 'from the largest number of cells to the smallest' : `grouped by ${by}`}. The arrow keys go from mark to mark.`);
  mapLines(true); circle();
}
function mapLines(fresh) {
  const test = words(find.value), some = find.value.trim();
  lines.innerHTML = now.lines.map((l) => {
    const inside = by === 'cells' ? null : all.filter((m) => m[by] === l.name), hits = inside && some ? inside.filter((m) => test(m.text)).length : null;
    return `<g class="${fresh ? 'is-new' : ''}${hits === 0 ? ' is-out' : ''}"><path d="M${l.x.toFixed(1)} ${(l.y + 1.5).toFixed(1)}h${l.w.toFixed(1)}"/><text x="${l.x.toFixed(1)}" y="${(l.y + 20).toFixed(1)}">${l.name}${l.count ? ` <tspan>${hits === null ? l.count : `${hits}/${l.count}`}</tspan>` : ' <tspan>cells</tspan>'}</text></g>`;
  }).join('');
}
function circle() {
  const m = at && byId.get(at); ring.toggleAttribute('hidden', !m); if (!m) return;
  ring.innerHTML = shape(m, m.p.s + 9); ring.style.transform = m.el.style.transform; ring.style.transitionDelay = m.el.style.transitionDelay;
}

/* ---- the panel: a card, the hits of a search, or what the grouping shows */
const bins = [['Over 100,000', 1e5], ['30,000 to 100,000', 3e4], ['10,000 to 30,000', 1e4], ['3,000 to 10,000', 3e3], ['Under 3,000', 1], ['Not reported', 0]];
const group = (m) => (by === 'cells' ? bins.find((b) => m.cells >= b[1])[0] : m[by]);
function groups() { const g = new Map(); all.forEach((m) => { const e = g.get(group(m)) || { name: group(m), n: 0, cells: 0 }; e.n++; e.cells += m.cells; g.set(e.name, e); }); return [...g.values()]; }
const first = (g, key) => [...g].sort((a, b) => b[key] - a[key]);
/** title, sentence, groups in their order, name of the first column */
const views = {
  tissue(g) { return ['By tissue', `${first(g, 'n')[0].name} has the most data sets, ${low(first(g, 'cells')[0].name)} the most cells. ${g.filter((e) => e.n === 1).length} of the ${g.length} labels have a single data set.`, first(g, 'cells'), 'Tissue']; },
  organism(g) { const s = first(g, 'n'); return ['By organism', `${s[0].name} and ${low(s[1].name)} make up ${s[0].n + s[1].n} of the 200 data sets.`, s, 'Organism']; },
  assay(g) { const top = Math.max(...all.filter((m) => m.square).map((m) => m.cells)); return ['By assay', `As many data sets of each, but ${all.filter((m) => !m.square && m.cells > top).length} of the scRNA-seq sets are larger than the largest scATAC-seq set, which has ${num(top)} cells.`, first(g, 'cells'), 'Assay']; },
  year(g) { return ['By year', `The year of the submission to GEO. Most data sets are from ${first(g.filter((e) => e.name !== 'No date'), 'n')[0].name}.`, g.sort((a, b) => +(a.name === 'No date') - +(b.name === 'No date') || a.name.localeCompare(b.name)), 'Year']; },
  cells(g) { const c = all.map((m) => m.cells).filter(Boolean).sort((a, b) => b - a), mid = c.length / 2; return ['By number of cells', `Half of the data sets with a number have fewer than ${num(Math.round((c[Math.ceil(mid) - 1] + c[Math.floor(mid)]) / 2))} cells. The two largest hold ${Math.round((100 * (c[0] + c[1])) / total)} % of all cells.`, bins.map((b) => g.find((e) => e.name === b[0])), 'Cells']; },
};
function overview() {
  const [title, text, list, name] = views[by](groups()), rest = list.length > 12 ? list.splice(9) : [], sum = (key) => rest.reduce((n, e) => n + e[key], 0);
  const row = (e, more) => `<tr${more ? '' : ` data-g="${e.name}"`}><th scope="row">${e.name}</th><td>${e.n}</td><td>${e.cells ? num(e.cells) : '–'}</td></tr>`;
  return `<h2>${title}</h2><p>${text} Pick a mark to read its card.</p><table class="c-tally"><thead><tr><th scope="col">${name}</th><td>Data sets</td><td>${by === 'cells' ? 'Together' : 'Cells'}</td></tr></thead><tbody>${list.map((e) => row(e)).join('')}${rest.length ? row({ name: `${rest.length} more`, n: sum('n'), cells: sum('cells') }, true) : ''}</tbody></table>`;
}
function show() {
  const m = at && byId.get(at), q = find.value.trim();
  document.body.classList.toggle('has-card', !!m && view === 'marks');
  if (m) {
    panel.innerHTML = cardOfRow(m.tr, document.body.dataset.atlas); const c = panel.firstChild;
    c.insertAdjacentHTML('beforeend', '<div class="c-step"><button type="button" data-step="-1">Previous</button><button type="button" data-step="1">Next</button></div><button type="button" class="c-close" aria-label="Close the card"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" aria-hidden="true"><path d="m5 5 14 14M19 5 5 19"/></svg></button>');
    return;
  }
  const hits = q ? all.filter((e) => words(q)(e.text)).sort((a, b) => b.cells - a.cells) : [];
  panel.innerHTML = q ? `<h2>${hits.length ? `${sets(hits.length)} with “<span></span>”` : 'No data set with “<span></span>”'}</h2><ul class="c-hits">${hits.slice(0, 9).map((e) => `<li><button type="button" data-id="${e.id}"><i class="f-well${e.square ? ' is-square' : ''}"${e.square ? ' data-kind="simulated"' : ''}></i><b>${e.id}</b><span>${e.cells ? num(e.cells) : 'n. r.'}</span></button></li>`).join('')}</ul>${hits.length > 9 ? `<p class="f-soft">and ${hits.length - 9} more, all lit up on the left</p>` : ''}`
    : overview();
  if (q) panel.querySelector('h2 span').textContent = q;
}

/* ---- what changes */
function address() {
  const q = new URLSearchParams(); if (by !== 'tissue') q.set('by', by); if (find.value.trim()) q.set('q', find.value.trim()); if (at) q.set('id', at); if (view === 'table') q.set('view', 'table');
  history.replaceState(null, '', location.pathname + (q.size ? `?${q}` : ''));
}
function pick(id) {
  if (at) { const o = byId.get(at); o.el.setAttribute('aria-selected', 'false'); o.tr.classList.remove('is-here'); }
  at = byId.has(id) ? id : null; if (at) { const m = byId.get(at); m.el.setAttribute('aria-selected', 'true'); m.tr.classList.add('is-here'); svg.setAttribute('aria-activedescendant', m.el.id); } else svg.removeAttribute('aria-activedescendant');
  circle(); show(); address();
}
function search() {
  const test = words(find.value), some = !!find.value.trim(), hits = list.filter((r) => test(r.text));
  all.forEach((m) => m.el.classList.toggle('is-out', some && !test(m.text)));
  count.textContent = some ? `${hits} of 200` : '200 data sets'; if (now) mapLines(false); show(); address();
}
const press = (key, value) => $$(`[data-${key}][aria-pressed]`).forEach((b) => b.setAttribute('aria-pressed', b.dataset[key] === value));
function look(v) { view = v; press('view', v); press('by', v === 'marks' ? by : ''); $('.c-stage').hidden = v !== 'marks'; $('.c-list').hidden = v === 'marks'; if (v === 'marks') draw(false); show(); address(); }

/* ---- pointer and keys */
function near(e, reach) {
  const r = svg.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top; let best = null, d0 = reach;
  for (const m of all) { if (m.el.classList.contains('is-out')) continue; const d = Math.hypot(m.p.x - x, m.p.y - y) - m.p.s / 2; if (d < d0) { d0 = d; best = m; if (d < 0) break; } }
  return best;
}
function hint(m) {
  tip.hidden = !m; svg.style.cursor = m ? 'pointer' : ''; if (!m) return;
  tip.innerHTML = `<b>${m.id}</b> ${sample(m.organism, m.tissue)}, ${m.cells ? `${num(m.cells)} cells` : 'cells not reported'}`;
  const w = tip.offsetWidth, h = tip.offsetHeight, up = m.p.y - m.p.s / 2 - h - 8; tip.style.transform = `translate(${Math.max(0, Math.min(wide - w, m.p.x - w / 2)).toFixed(0)}px,${(up < -14 ? m.p.y + m.p.s / 2 + 8 : up).toFixed(0)}px)`;
}
svg.addEventListener('pointermove', (e) => { if (e.pointerType === 'mouse') hint(near(e, 10)); });
svg.addEventListener('pointerleave', () => hint(null));
svg.addEventListener('click', (e) => { const m = near(e, e.pointerType === 'mouse' ? 10 : 24); pick(m && m.id !== at ? m.id : null); });
svg.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') return pick(null);
  const dir = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowDown: [0, 1], ArrowUp: [0, -1] }[e.key]; if (!dir) return;
  e.preventDefault(); hint(null); const free = all.filter((m) => !m.el.classList.contains('is-out')); if (!at) return pick((free.find((m) => m.order === 0) || free[0])?.id);
  const p = byId.get(at).p; let best = null, c0 = Infinity;
  for (const m of free) { const dx = m.p.x - p.x, dy = m.p.y - p.y, along = dx * dir[0] + dy * dir[1], off = Math.abs(dx * dir[1] + dy * dir[0]); if (along < 1) continue; const c = along + 2.2 * off; if (c < c0) { c0 = c; best = m; } }
  if (best) pick(best.id);
});
panel.addEventListener('click', (e) => {
  const b = e.target.closest('button'); if (!b) return;
  if (b.dataset.id) pick(b.dataset.id);
  else if (b.dataset.step) { const free = all.filter((m) => !m.el.classList.contains('is-out')).sort((a, c) => a.order - c.order), i = free.findIndex((m) => m.id === at), n = free.length; pick(free[(i + +b.dataset.step + n) % n].id); panel.querySelector(`[data-step="${b.dataset.step}"]`).focus(); }
  else { pick(null); svg.focus({ preventScroll: true }); }
});
const only = (name) => all.forEach((m) => m.el.classList.toggle('is-dim', !!name && group(m) !== name));
panel.addEventListener('pointerover', (e) => only(e.target.closest('tr')?.dataset.g)); panel.addEventListener('pointerleave', () => only());
addEventListener('keydown', (e) => { if (e.key === 'Escape' && at && !svg.contains(document.activeElement)) pick(null); });
find.addEventListener('input', () => { if (at) pick(null); search(); });
find.addEventListener('keydown', (e) => { if (e.key === 'Enter') { const hit = all.filter((m) => words(find.value)(m.text)).sort((a, b) => b.cells - a.cells)[0]; if (hit) pick(hit.id); } });
$$('button[data-by]').forEach((b) => b.addEventListener('click', () => { by = b.dataset.by; hint(null); if (view !== 'marks') look('marks'); else { press('by', by); draw(true); show(); address(); } }));
$$('button[data-view]').forEach((b) => b.addEventListener('click', () => look(b.dataset.view)));
new ResizeObserver(() => { if (view === 'marks' && Math.floor(box.clientWidth) !== wide) draw(false); }).observe(box);

/* ---- start from the address */
const q = new URLSearchParams(location.search); if (q.get('by') in views) by = q.get('by');
find.value = q.get('q') || ''; if (byId.has(q.get('id'))) at = q.get('id');
look(q.get('view') === 'table' ? 'table' : 'marks'); search(); if (at) pick(at);
