/* A table that can be sorted by its column heads and filtered. A row is found by all its words; numbers and dates sort by data-v. */
export function table(/** @type {any} */ el, /** @type {{ onsort?: (column: number, down: boolean) => void }} */ { onsort } = {}) {
  const body = el.tBodies[0], rows = [...body.rows].map((tr) => ({ tr, text: tr.textContent.toLowerCase().replace(/\s+/g, ' ') })), heads = [...el.tHead.rows[0].cells];
  const value = (tr, i) => { const td = tr.cells[i], v = td.dataset.v; return v === undefined ? td.textContent.trim().toLowerCase() : +v; };
  const now = () => heads.findIndex((th) => th.hasAttribute('aria-sort'));
  function sort(i, down) {
    heads.forEach((th, j) => (j === i ? th.setAttribute('aria-sort', down ? 'descending' : 'ascending') : th.removeAttribute('aria-sort')));
    const s = down ? -1 : 1, list = rows.map((r, n) => [value(r.tr, i), n, r.tr]);
    list.sort(([a, n], [b, m]) => (a === b ? n - m : typeof a === 'number' ? (a === -1 || b === -1 ? b - a : s * (a - b)) : s * a.localeCompare(b, 'en', { numeric: true })));   // -1: no number, always last
    body.append(...list.map((r) => r[2])); if (onsort) onsort(i, down);
  }
  heads.forEach((th, i) => th.querySelector('button')?.addEventListener('click', () => sort(i, now() === i ? th.getAttribute('aria-sort') === 'ascending' : th.classList.contains('is-num'))));
  return { rows, sort, now, filter(test) { let n = 0; for (const r of rows) { const ok = test(r); r.tr.hidden = !ok; n += ok; } return n; } };
}

/** the words of a search as a test for a text */
export const words = (q) => { const w = q.toLowerCase().trim().split(/\s+/).filter(Boolean); return (text) => w.every((x) => text.includes(x)); };
