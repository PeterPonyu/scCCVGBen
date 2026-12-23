/* Methods and metrics: tiles that regroup. A tile is a link to its record page; a click fetches that page and opens its card beside the tiles.
   Grouping, search and picked record stand in the address: ?by=year&id=GAT */
import { words } from './table.js';

const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
const box = $('.c-tiles'), panel = $('.c-panel'), find = $('[data-find]'), count = $('.c-count'), tiles = $$('.c-tile'), start = panel.innerHTML, buttons = $$('button[data-by]');
const first = buttons[0].dataset.by, still = matchMedia('(prefers-reduced-motion: reduce)');
const rank = JSON.parse(box.dataset.rank);                                             // the groups that do not stand from A to Z
let by = first, at = null;

function group(kind, move) {
  const old = new Map(tiles.map((t) => [t, t.getBoundingClientRect()])), groups = new Map();
  tiles.forEach((t) => groups.set(t.dataset[kind], [...(groups.get(t.dataset[kind]) || []), t]));
  const place = (name) => { const i = (rank[kind] || []).indexOf(name); return i < 0 ? 99 : i; };
  box.replaceChildren(...[...groups].sort((a, b) => place(a[0]) - place(b[0]) || a[0].localeCompare(b[0])).map(([name, list]) => {
    const s = document.createElement('section'), h = document.createElement('h2'), n = document.createElement('span'), d = document.createElement('div');
    s.className = 'c-group'; s.style.setProperty('--n', String(list.length)); n.textContent = String(list.length); h.append(`${name} `, n); d.append(...list); s.append(h, d); return s;
  }));
  buttons.forEach((b) => b.setAttribute('aria-pressed', b.dataset.by === kind)); by = kind;
  if (!move || still.matches) return;
  tiles.forEach((t, i) => { const a = old.get(t), b = t.getBoundingClientRect(); t.animate([{ transform: `translate(${a.left - b.left}px,${a.top - b.top}px)` }, { transform: 'none' }], { duration: 520, delay: (i % 10) * 9, easing: 'cubic-bezier(.4,.05,.2,1)', fill: 'backwards' }); });
  $$('.c-group h2').forEach((h) => h.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 380, delay: 220, fill: 'backwards' }));
}
function address() {
  const q = new URLSearchParams(); if (by !== first) q.set('by', by); if (find.value.trim()) q.set('q', find.value.trim()); if (at) q.set('id', at.id);
  history.replaceState(null, '', location.pathname + (q.size ? `?${q}` : ''));
}
async function pick(t) {
  if (at) at.removeAttribute('aria-current');
  at = t; document.body.classList.toggle('has-card', !!t); address();
  if (!t) { panel.innerHTML = start; return; }
  t.setAttribute('aria-current', 'true');
  let page;
  try { const r = await fetch(t.href); if (!r.ok) throw new Error(String(r.status)); page = new DOMParser().parseFromString(await r.text(), 'text/html'); } catch { location.href = t.href; return; }
  if (at !== t) return;
  const card = document.adoptNode(page.querySelector('.c-card')), title = card.querySelector('h1'), h2 = document.createElement('h2'), full = document.createElement('a'), close = document.createElement('button');
  h2.append(...title.childNodes); title.replaceWith(h2);
  full.className = 'f-btn'; full.href = t.href; full.textContent = 'Full card'; card.querySelector('.f-row').prepend(full);
  const small = card.querySelector('svg[data-mini]'); if (small) small.innerHTML = t.querySelector('svg').innerHTML;
  close.type = 'button'; close.className = 'c-close'; close.setAttribute('aria-label', 'Close the card');
  close.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" aria-hidden="true"><path d="m5 5 14 14M19 5 5 19"/></svg>';
  card.append(close); panel.replaceChildren(card);
}
function search() {
  const test = words(find.value); let n = 0;
  tiles.forEach((t) => { const ok = test(`${t.textContent} ${Object.values(t.dataset).join(' ')}`.toLowerCase()); t.classList.toggle('is-out', !ok); n += ok; });
  count.textContent = find.value.trim() ? `${n} of ${tiles.length}` : count.dataset.all; address();
}

box.addEventListener('click', (e) => { const t = e.target.closest('.c-tile'); if (!t || e.ctrlKey || e.metaKey || e.shiftKey) return; e.preventDefault(); pick(t === at ? null : t); });
panel.addEventListener('click', (e) => { if (e.target.closest('.c-close')) { const t = at; pick(null); if (t) t.focus(); } });
addEventListener('keydown', (e) => { if (e.key === 'Escape' && at) { const t = at; pick(null); t.focus(); } });
buttons.forEach((b) => b.addEventListener('click', () => { group(b.dataset.by, true); address(); }));
find.addEventListener('input', search);

const q = new URLSearchParams(location.search), id = q.get('id'), one = tiles.find((t) => t.id === id);
find.value = q.get('q') || '';
if (q.get('by') !== first && buttons.some((b) => b.dataset.by === q.get('by'))) group(q.get('by'), false);
if (find.value) search();
if (one) pick(one);
