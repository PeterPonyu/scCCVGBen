/* /resource-integration/: which studies, metrics and methods of this benchmark the other sites also show.
   Counted from the shared index of the sites; without it the page keeps its links and leaves the columns out. */
const atac = (e) => /ATAC/.test(e.kind) && !/RNA/.test(e.kind);
const number = (key) => +key.replace(/\D/g, '') || 1e12;

fetch('/assets/chain/chain.json').then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.json(); }).then((c) => {
  const mine = Object.entries(c.data).filter(([, e]) => e.cards).sort((a, b) => +atac(a[1]) - +atac(b[1]) || number(a[0]) - number(b[0])).map(([, e]) => e);
  const shared = (list, site) => Object.values(list).filter((e) => e.cards && e[site]).length;
  document.querySelectorAll('[data-site]').forEach((/** @type {HTMLElement} */ tr) => {
    const site = tr.dataset.site, bars = (test) => mine.map((e, i) => (test(e) ? `M${i + 0.5} 0v10` : '')).join('');
    const counts = { data: mine.filter((e) => e[site]).length, metrics: shared(c.metrics, site), methods: shared(c.methods, site) };
    tr.querySelector('.c-bars').innerHTML = `<svg viewBox="0 0 ${mine.length} 10" preserveAspectRatio="none" role="img" aria-label="${counts.data} of ${mine.length} studies">
      <path class="is-none" d="${bars((e) => !e[site])}"/><path d="${bars((e) => e[site] && !atac(e))}"/><path class="is-atac" d="${bars((e) => e[site] && atac(e))}"/></svg>`;
    for (const [key, n] of Object.entries(counts)) tr.querySelector(`[data-n="${key}"]`).textContent = String(n);
  });
  document.querySelectorAll('.c-shared').forEach((/** @type {HTMLElement} */ e) => { e.hidden = false; });
}).catch(() => {});
