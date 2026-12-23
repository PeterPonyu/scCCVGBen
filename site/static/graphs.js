/* The same 60 cells, five graphs: the drawing on the start page and on the pages of the five graph constructions.
   The cells are made up. The rules are those of scccvgben/graphs/construction.py: the k nearest cells by Euclidean or by cosine
   distance, joined when either cell chose the other; shared nearest cells (at least 1/15 of k); mutual nearest cells; a Gaussian
   weight of at least 0.9, sigma being the median distance. An edge is counted once, and self-loops are left out. */
(() => {
  const box = document.querySelector('[data-graphs]'), minis = document.querySelectorAll('[data-mini]'); if (!box && !minis.length) return;
  const P = [[2, 5.82], [2.71, 6.72], [2.28, 8.04], [2.99, 7.41], [3, 6.54], [1.68, 7.29], [2.57, 8.04], [2.36, 6], [2.32, 6.63], [2.04, 7.33],
    [3.3, 6.62], [1.42, 6.39], [1.97, 7.66], [1.91, 6.84], [2.3, 6.96], [2.86, 6.95], [2.16, 6.33], [2.79, 5.95], [1.54, 6.65], [2.33, 7.27],
    [2.6, 7.1], [3.22, 8.04], [2.45, 5.66], [2.55, 6.23], [3.91, 1.89], [6.63, 2.79], [3.31, 0.9], [4.74, 2.25], [2.93, 1.57], [3.43, 1.3],
    [5.54, 2.81], [7.73, 2.89], [7.1, 2.85], [7.82, 4.2], [3.46, 1.82], [4.35, 2.47], [6.31, 3.14], [5.23, 2.4], [5.56, 2.1], [7.33, 3.54],
    [4.47, 1.94], [7.93, 8.3], [8.52, 7.16], [7.69, 6.78], [7.76, 9.16], [6.05, 5.35], [5.02, 7.04], [9.58, 6.4], [6.49, 7.44], [6.56, 9.34],
    [6.07, 8.23], [8.44, 6.42], [6.2, 6.69], [5.02, 7.99], [4.4, 7.1], [3.9, 6.92], [5.37, 7.43], [1.22, 3.01], [9.53, 1.11], [4.66, 9.34]];
  const n = P.length, U = 56, X = (p) => 28 + p[0] * U, Y = (p) => 576 - p[1] * U, O = [28, 576], $ = (s) => box.querySelector(s), $$ = (s) => [...box.querySelectorAll(s)];
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]), angle = (p) => Math.atan2(p[1], p[0]);
  const cosine = (a, b) => 1 - (a[0] * b[0] + a[1] * b[1]) / (Math.hypot(...a) * Math.hypot(...b));
  const pairs = []; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) pairs.push([i, j]);
  const sorted = pairs.map(([i, j]) => dist(P[i], P[j])).sort((a, b) => a - b), half = sorted.length / 2, sigma = (sorted[half - 1] + sorted[half]) / 2;
  const reach = sigma * Math.sqrt(-2 * Math.log(.9));

  // each rule gives the list of cells every cell chose (own) and the edges [i, j, weight]
  const near = (f, k) => P.map((p, i) => P.map((_, j) => j).filter((j) => j !== i).sort((a, b) => f(p, P[a]) - f(p, P[b])).slice(0, k));
  const either = (own) => pairs.filter(([i, j]) => own[i].includes(j) || own[j].includes(i)).map((e) => [...e, .4]);
  const rules = {
    kNN_euclidean: (k) => { const own = near(dist, k); return { own, edges: either(own) }; },
    kNN_cosine: (k) => { const own = near(cosine, k); return { own, edges: either(own) }; },
    snn: (k) => { const own = near(dist, k); return { own, edges: pairs.map(([i, j]) => [i, j, own[i].filter((x) => own[j].includes(x)).length / k]).filter((e) => e[2] >= 1 / 15 - 1e-9) }; },
    mutual_knn: (k) => { const own = near(dist, k); return { own, edges: pairs.filter(([i, j]) => own[i].includes(j) && own[j].includes(i)).map((e) => [...e, .4]) }; },
    gaussian_threshold: () => ({ own: null, edges: pairs.map(([i, j]) => [i, j, Math.exp(-(dist(P[i], P[j]) ** 2) / (2 * sigma ** 2))]).filter((e) => e[2] >= .9).map(([i, j, w]) => [i, j, (w - .9) * 10]) }),
  };
  const names = Object.keys(rules), kept = {};
  const graph = (name, k) => kept[name + k] ||= (() => {
    const g = rules[name](k), to = P.map(() => []); g.edges.forEach(([i, j]) => { to[i].push(j); to[j].push(i); });
    const seen = new Set(); let parts = 0; P.forEach((_, i) => { if (seen.has(i)) return; parts++; const q = [i]; while (q.length) { const a = q.pop(); if (!seen.has(a)) { seen.add(a); q.push(...to[a]); } } });
    const deg = to.map((a) => a.length); return { ...g, to, deg, parts, alone: deg.filter((d) => !d).length, mean: 2 * g.edges.length / n, min: Math.min(...deg), max: Math.max(...deg) };
  })();

  const small = (g) => { const x = (p) => (3 + p[0] * 9.5).toFixed(1), y = (p) => (97 - p[1] * 9.5).toFixed(1); return `<path d="${g.edges.map(([i, j]) => `M${x(P[i])} ${y(P[i])}L${x(P[j])} ${y(P[j])}`).join('')}"/>${P.map((p) => `<circle cx="${x(p)}" cy="${y(p)}" r="1.9"/>`).join('')}`; };
  minis.forEach((s) => { s.innerHTML = small(graph(s.dataset.mini, 5)); }); if (!box) return;

  // drawing: the edges of one width are one path; edges that stay do not move, new ones grow, the others fade
  const width = [1, 1.5, 2.1, 2.9], step = (w) => Math.min(3, Math.floor(w * 4)), line = ([i, j]) => `M${X(P[i]).toFixed(1)} ${Y(P[i]).toFixed(1)}L${X(P[j]).toFixed(1)} ${Y(P[j]).toFixed(1)}`;
  const paths = (edges) => width.map((w, s) => { const d = edges.filter((e) => step(e[2]) === s).map(line).join(''); return d && `<path d="${d}" stroke-width="${w}"/>`; }).join('');
  $('.g-plot').insertAdjacentHTML('afterbegin', `<svg viewBox="0 0 604 604" tabindex="0" role="listbox"><path class="g-axes" d="M28 14V576H592"/><g class="g-geo"></g><g class="g-out"></g><g class="g-stay"></g><g class="g-in"></g><g class="g-hot"></g><g class="g-cells">${P.map((p, i) => `<circle id="g-c${i}" role="option" aria-label="Cell ${i + 1}" cx="${X(p).toFixed(1)}" cy="${Y(p).toFixed(1)}" r="5"/>`).join('')}</g></svg>`);
  const svg = $('.g-plot svg'), slider = $('.g-k input'), fixed = 'fixed' in box.dataset, plural = (c, w) => `${c} ${w}${c === 1 ? '' : 's'}`;
  let now = box.dataset.graphs, k = +slider.value, at = null, last = null;

  function draw(quiet) {
    const g = graph(now, k), key = (e) => e[0] * n + e[1], old = new Map((last ? last.edges : []).map((e) => [key(e), e])), next = new Set(g.edges.map(key));
    const stay = quiet || !last ? g.edges : g.edges.filter((e) => old.has(key(e)));
    $('.g-stay').innerHTML = paths(stay);
    $('.g-in').innerHTML = quiet || !last ? '' : paths(g.edges.filter((e) => !old.has(key(e))));
    $('.g-out').innerHTML = quiet || !last ? '' : paths([...old.values()].filter((e) => !next.has(key(e))));
    last = g;
    const free = now === 'gaussian_threshold';
    slider.disabled = free; $('.g-k').classList.toggle('is-off', free); $('.g-k output').textContent = free ? 'not used by this rule' : k;
    const f = { edges: g.edges.length, mean: `${g.mean.toFixed(1)} (${g.min} to ${g.max})`, alone: g.alone, parts: g.parts };
    $$('[data-f]').forEach((e) => { e.textContent = f[e.dataset.f]; });
    $$('.g-def').forEach((e) => { e.hidden = e.dataset.def !== now; });
    $$('.g-pick [data-graph]').forEach((b) => { if (!fixed) b.setAttribute('aria-pressed', b.dataset.graph === now); const t = graph(b.dataset.graph, k); b.querySelector('.g-n').textContent = `${t.edges.length} edges`; b.querySelector('svg').innerHTML = small(t); });
    svg.setAttribute('aria-label', `60 cells joined by the rule ${now}${free ? '' : `, k = ${k}`}: ${g.edges.length} edges, ${g.mean.toFixed(1)} neighbours per cell on average. The arrow keys move between the cells.`);
    pick(at);
  }

  function bars() {
    const g = graph(now, k), top = Math.max(...names.map((m) => graph(m, k).max)), c = Array(top + 1).fill(0); g.deg.forEach((d) => c[d]++);
    const most = Math.max(...c), tick = top > 30 ? 20 : top > 12 ? 10 : 5, own = at === null ? -1 : g.deg[at];
    $('.g-hist').innerHTML = `<div>${c.map((v, i) => `<i${i === own ? ' class="is-at"' : ''} style="height:${(v / most * 100).toFixed(1)}%"></i>`).join('')}</div><p>${Array.from({ length: Math.floor(top / tick) + 1 }, (_, i) => `<span style="left:${((i * tick + .5) / (top + 1) * 100).toFixed(2)}%">${i * tick}</span>`).join('')}</p><p>neighbours of a cell</p>`;
  }

  // one cell: its edges, and the shape that shows why it has them
  function pick(i) {
    at = i; const g = graph(now, k), geo = $('.g-geo'), hot = $('.g-hot'), say = $('.g-say');
    svg.classList.toggle('is-picked', i !== null); $$('.g-cells .is-on,.g-cells .is-at').forEach((c) => c.classList.remove('is-on', 'is-at')); $$('.g-cells [aria-selected]').forEach((c) => c.removeAttribute('aria-selected')); geo.innerHTML = hot.innerHTML = ''; bars();
    if (i === null) { svg.removeAttribute('aria-activedescendant'); say.textContent = 'Pick a cell to see which cells it is joined to, and why.'; return; }
    const c = (j) => $(`#g-c${j}`), p = P[i], own = g.own && g.own[i], to = g.to[i];
    svg.setAttribute('aria-activedescendant', `g-c${i}`); c(i).classList.add('is-at'); c(i).setAttribute('aria-selected', 'true'); to.forEach((j) => c(j).classList.add('is-on'));
    hot.innerHTML = paths(g.edges.filter((e) => e[0] === i || e[1] === i));
    const ring = (r) => `<circle cx="${X(p)}" cy="${Y(p)}" r="${(r * U).toFixed(1)}"/>`, name = `Cell ${i + 1}`, more = own ? to.filter((j) => !own.includes(j)).length : 0;
    // the rim of the chosen k: half-way between the k-th and the next cell, so that the shape holds these k and no other
    const rim = (f) => { const d = P.map((q, j) => [f(q), j]).filter((e) => e[1] !== i).map((e) => e[0]).sort((a, b) => a - b); return Math.min(d[k - 1] * 1.12, (d[k - 1] + d[k]) / 2); }, circle = () => ring(rim((q) => dist(p, q)));
    const extra = more ? ` and ${plural(more, 'cell')} that ${more === 1 ? 'has' : 'have'} it among ${more === 1 ? 'its' : 'their'} own ${k}` : '';
    let text;
    if (now === 'kNN_euclidean') { geo.innerHTML = circle(); text = `the ${k} nearest, inside the circle,${extra || ' and no other'}`; }
    if (now === 'kNN_cosine') {
      const w = rim((q) => Math.abs(angle(q) - angle(p))), lo = angle(p) - w, hi = angle(p) + w, far = 860, e = (t) => `${(O[0] + far * Math.cos(t)).toFixed(1)} ${(O[1] - far * Math.sin(t)).toFixed(1)}`;
      geo.innerHTML = `<path d="M${O.join(' ')}L${e(lo)}L${e(hi)}Z"/>`; text = `the ${k} closest in direction, inside the wedge,${extra || ' and no other'}`;
    }
    if (now === 'snn') { geo.innerHTML = circle(); text = `each has at least one of the ${k} cells in the circle among its own ${k} nearest`; }
    if (now === 'mutual_knn') {
      geo.innerHTML = circle() + own.filter((j) => !to.includes(j)).map((j) => `<path class="is-no" d="${line([i, j])}"/>`).join('');
      say.textContent = to.length === k ? `${name} is joined to all ${k} cells in the circle: each has it among its own ${k} nearest.` : `${name} is joined to ${to.length || 'none'} of the ${k} cells in the circle. The other${k - to.length > 1 ? 's, with dashed lines,' : ', with a dashed line,'} ${k - to.length > 1 ? 'do' : 'does'} not have it among ${k - to.length > 1 ? 'their' : 'its'} own ${k} nearest.`; return;
    }
    if (now === 'gaussian_threshold') { geo.innerHTML = ring(reach); text = to.length ? 'all that lie inside the circle, which has the same size for every cell' : ''; }
    say.textContent = to.length ? `${name} is joined to ${plural(to.length, 'cell')}: ${text}.` : `${name} is alone: no other cell lies inside the circle, which has the same size for every cell.`;
  }

  svg.addEventListener('pointerdown', (e) => {
    const m = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse()); let best = null, d = 44;
    P.forEach((p, i) => { const r = Math.hypot(X(p) - m.x, Y(p) - m.y); if (r < d) { d = r; best = i; } });
    pick(best === at ? null : best);
  });
  svg.addEventListener('keydown', (e) => {
    const go = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key]; if (e.key === 'Escape') return pick(null); if (!go) return; e.preventDefault();
    if (at === null) return pick(0);
    let best = null, low = 1e9; P.forEach((p, i) => { const x = p[0] - P[at][0], y = p[1] - P[at][1], f = x * go[0] + y * go[1], side = Math.abs(x * go[1]) + Math.abs(y * go[0]); if (i !== at && f > 0 && f >= side * .7 && f + side * 1.6 < low) { low = f + side * 1.6; best = i; } });
    if (best !== null) pick(best);
  });
  const keep = () => { if (fixed) return; const q = new URLSearchParams(location.search); q.set('graph', now); k === 5 ? q.delete('k') : q.set('k', k); history.replaceState(null, '', '?' + q + location.hash); };
  slider.addEventListener('input', () => { k = +slider.value; draw(true); });
  slider.addEventListener('change', keep);
  if (!fixed) $$('.g-pick button').forEach((b) => b.addEventListener('click', () => { if (b.dataset.graph === now) return; now = b.dataset.graph; draw(); keep(); }));
  const q = new URLSearchParams(location.search); if (!fixed && rules[q.get('graph')]) now = q.get('graph'); if (+q.get('k') >= 2 && +q.get('k') <= 15) slider.value = k = Math.round(+q.get('k'));
  box.classList.add('is-ready'); draw(true);
})();
