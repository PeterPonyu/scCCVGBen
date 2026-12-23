/* The register: find while typing, by tissue or by organism, closed groups on a phone. Without this script everything is open and in the order of the tissues. */
(() => {
  const reg = document.querySelector('.a-reg'); if (!reg) return;
  const find = document.querySelector('[data-find]'), found = document.querySelector('.a-found'), items = [...reg.querySelectorAll('li')], small = matchMedia('(max-width:640px)').matches;
  const groups = () => [...reg.children], tissues = groups().map((g) => [g, [...g.querySelectorAll('li')]]), cap = (s) => s[0].toUpperCase() + s.slice(1);
  const fold = () => { if (small) groups().forEach((g) => { g.open = false; }); };
  fold();

  function by(kind) {
    reg.dataset.by = document.querySelector('.a-key').dataset.by = kind; document.querySelectorAll('[data-by][aria-pressed]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.by === kind));
    if (kind === 'tissue') { reg.replaceChildren(...tissues.map(([g, li]) => { g.querySelector('ul').append(...li); return g; })); }
    else {
      const key = (li) => li.dataset.o + (li.classList.contains('is-atac') ? ' ATAC' : ' RNA'), all = new Map();
      tissues.forEach(([, list]) => list.forEach((li) => all.set(key(li), [...(all.get(key(li)) || []), li])));
      reg.replaceChildren(...[...all].sort((a, b) => b[1].length - a[1].length).map(([name, list]) => {
        const d = document.createElement('details'); d.open = true; d.innerHTML = `<summary><h3>${cap(name.replace(/ (RNA|ATAC)$/, ', $1'))}</h3><span></span></summary><ul></ul>`; d.querySelector('ul').append(...list); return d;
      }));
      fold();
    }
    filter();
  }

  // the names of methods and metrics further down the page can be found from here too
  const names = [...document.querySelectorAll('[data-name]')].map((e) => { const a = e.matches('a') ? e : e.querySelector('a'), row = e.closest('li,tr,.a-defs>div'); return [a, `${a.textContent} ${e.closest('.a-pairs,thead') ? '' : row ? row.textContent : ''}`.toLowerCase()]; });
  function filter() {
    const words = find.value.toLowerCase().trim().split(/\s+/).filter(Boolean); let hits = 0;
    items.forEach((li) => { const ok = words.every((w) => li.dataset.q.includes(w)); li.hidden = !ok; hits += ok; });
    groups().forEach((g) => { const c = [...g.querySelectorAll('li')].filter((li) => !li.hidden).length; g.hidden = !c; g.querySelector('summary span').textContent = c; if (words.length) g.open = true; });
    if (!words.length) { fold(); found.hidden = true; return; }
    const more = names.filter(([, t]) => words.every((w) => t.includes(w))).slice(0, 12);
    found.hidden = false; found.replaceChildren(`${hits || 'No'} data set${hits === 1 ? '' : 's'}${more.length ? '. Methods and metrics: ' : '.'}`);
    more.forEach(([a]) => { const l = document.createElement('a'); l.href = a.href; l.className = 'f-link'; l.textContent = a.textContent; l.dataset.kind = a.closest('[data-kind]').dataset.kind; found.append(l); });
  }
  find.addEventListener('input', filter);
  document.querySelectorAll('[data-by][aria-pressed]').forEach((b) => b.addEventListener('click', () => by(b.dataset.by)));
})();
