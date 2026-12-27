/* /datasets/: the table with search, assay, organism and sorting. The study plate above shows the same choice:
   it dims the studies that the filter leaves out, and a well picked there marks its row. */
import { table, words } from './table.js';

const $ = (s) => document.querySelector(s);
const find = $('[data-find]'), org = $('[data-organism]'), order = $('[data-order]'), seg = /** @type {HTMLElement[]} */ ([...document.querySelectorAll('[data-assay]')]), plate = $('well-plate'), count = $('.c-count');
const list = table($('.c-list table'), { onsort: (i, down) => { order.value = `${i}${down ? 'd' : ''}`; address(); } });
const study = {};                                                                       // record -> GEO series on the plate
let assay = '';

function address() {
  const q = new URLSearchParams();
  if (find.value.trim()) q.set('q', find.value.trim());
  if (assay) q.set('assay', assay);
  if (org.value) q.set('organism', org.value);
  if (order.value !== order.dataset.first) q.set('order', order.value);
  history.replaceState(null, '', location.pathname + (q.size ? `?${q}` : ''));
}
function filter() {
  const test = words(find.value), keys = [];
  const n = list.filter((r) => {
    const d = r.tr.dataset, ok = (!assay || d.a === assay) && (!org.value || d.o === org.value) && test(r.text);
    if (ok && study[r.tr.id]) keys.push(study[r.tr.id]);
    return ok;
  });
  count.innerHTML = `<b>${n}</b> ${n === 1 ? 'data set' : 'data sets'}${n === 200 ? '' : ' of 200'}`;
  if (plate?.show) { if (n === 200) plate.show(); else plate.show(keys); }
  address();
}
const press = (v) => { assay = v; seg.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.assay === v))); };
const sortBy = (v) => list.sort(parseInt(v, 10), v.endsWith('d'));

const q = new URLSearchParams(location.search), wish = q.get('order');
find.value = q.get('q') || ''; org.value = q.get('organism') || ''; press(q.get('assay') || '');
if (wish && [...order.options].some((o) => o.value === wish)) sortBy(wish);
fetch('/assets/chain/chain.json').then((r) => r.json()).then((c) => { for (const [k, e] of Object.entries(c.data)) if (e.cards) study[e.cards.split('/')[2]] = k; filter(); }).catch(() => {});
find.addEventListener('input', filter);
org.addEventListener('change', filter);
order.addEventListener('change', () => sortBy(order.value));
seg.forEach((b) => b.addEventListener('click', () => { press(b.dataset.assay); filter(); }));
addEventListener('well', (/** @type {any} */ e) => list.rows.forEach((r) => r.tr.classList.toggle('is-here', study[r.tr.id] === e.detail.accession)));
filter();
