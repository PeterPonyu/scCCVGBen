/* The list of data sets: filter by word, assay and organism. The study plate above dims the studies that the filter leaves out,
   and a well picked there marks its record here. */
(() => {
  const table = document.querySelector('.a-book'); if (!table) return;
  const find = document.querySelector('[data-find]'), org = document.querySelector('[data-organism]'), seg = [...document.querySelectorAll('[data-assay]')], count = document.querySelector('.a-count'), plate = document.querySelector('well-plate');
  const rows = [...table.querySelectorAll('tr[data-a]')].map((tr) => ({ tr, path: tr.querySelector('a').pathname, text: `${tr.textContent} ${tr.dataset.t}`.toLowerCase() }));
  let assay = '', study = {};                                                        // study: page address -> GEO series on the plate
  fetch('/assets/chain/chain.json').then((r) => r.json()).then((c) => { for (const [k, e] of Object.entries(c.data)) if (e.atlas) study['/' + e.atlas] = k; filter(); }).catch(() => {});
  function filter() {
    const words = find.value.toLowerCase().trim().split(/\s+/).filter(Boolean), all = !words.length && !assay && !org.value; let hits = 0; const keys = [];
    rows.forEach(({ tr, text, path }) => { const ok = (!assay || tr.dataset.a === assay) && (!org.value || tr.dataset.o === org.value) && words.every((w) => text.includes(w)); tr.hidden = !ok; hits += ok; if (ok && study[path]) keys.push(study[path]); });
    table.querySelectorAll('tbody').forEach((b) => { const c = b.querySelectorAll('tr[data-a]:not([hidden])').length; b.hidden = !c; b.querySelector('.a-group span').textContent = c; const j = document.querySelector(`.a-jump [href="#${b.id}"]`); j.hidden = !c; j.querySelector('span').textContent = c; });
    count.innerHTML = `<b>${hits}</b> ${hits === 1 ? 'data set' : 'data sets'}${all ? '' : ' of 200'}`;
    if (plate && plate.show) { if (all) plate.show(); else plate.show(keys); }
    const q = new URLSearchParams(); if (find.value.trim()) q.set('q', find.value.trim()); if (assay) q.set('assay', assay); if (org.value) q.set('organism', org.value);
    history.replaceState(null, '', location.pathname + (q.size ? '?' + q : '') + location.hash);
  }
  const press = (v) => { assay = v; seg.forEach((b) => b.setAttribute('aria-pressed', b.dataset.assay === v)); };
  const q = new URLSearchParams(location.search); find.value = q.get('q') || ''; org.value = q.get('organism') || ''; press(q.get('assay') || '');
  find.addEventListener('input', filter); org.addEventListener('change', filter); seg.forEach((b) => b.addEventListener('click', () => { press(b.dataset.assay); filter(); }));
  addEventListener('well', (e) => { rows.forEach(({ tr, path }) => tr.classList.toggle('is-here', study[path] === e.detail.accession)); });
  filter();
})();
