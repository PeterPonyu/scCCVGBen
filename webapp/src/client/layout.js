/* Where the marks stand. A mark has the area of its number of cells; the marks of one group lie in a heap on a line.
   Used in the browser (field.js) and by the generator (build.mjs). No page, no drawing: numbers in, numbers out. */

const GAP = 1.6;

/** One mark. `k` is the side in pixels of a square that stands for one cell. A round mark is drawn with the diameter `s`,
 *  a square one with the side `s`; both have the area k² · cells. `r` is the radius that keeps other marks away
 *  (for a square with round corners: half its diagonal). Without a number of cells the mark is open and has a fixed size. */
export function mark(d, k) {
  const side = d.cells ? k * Math.sqrt(d.cells) : 9;
  const s = d.square ? side * 1.0214 : side * 1.1284;
  return { ...d, s, r: d.square ? s * 0.616 : s / 2 };
}

/** A heap: the largest mark first, each at the free place that is nearest to the middle of the line.
 *  `flat` below 1 gives a higher, narrower heap. Heights are measured upwards from the line. */
export function heap(marks, flat = 1) {
  const placed = [];
  for (const m of [...marks].sort((a, b) => b.r - a.r)) {
    let bx = 0, by = m.r, best = Infinity;
    const offer = (x, y) => {
      if (y < m.r - 0.01) return;
      const c = x * x + (flat * (y - m.r)) ** 2; if (c >= best - 0.01) return;
      for (const p of placed) { const dx = p.x - x, dy = p.y - y, far = p.r + m.r + GAP - 0.02; if (dx * dx + dy * dy < far * far) return; }
      bx = x; by = y; best = c;
    };
    offer(0, m.r);
    for (let i = 0; i < placed.length; i++) {
      const a = placed[i], ra = a.r + m.r + GAP, dy = a.y - m.r;
      if (Math.abs(dy) < ra) { const dx = Math.sqrt(ra * ra - dy * dy); offer(a.x - dx, m.r); offer(a.x + dx, m.r); }
      for (let j = 0; j < i; j++) {
        const b = placed[j], rb = b.r + m.r + GAP, ex = b.x - a.x, ey = b.y - a.y, dd = ex * ex + ey * ey;
        if (dd > (ra + rb) ** 2 || dd < 1e-9) continue;
        const d = Math.sqrt(dd), t = (ra * ra - rb * rb + dd) / (2 * d), h2 = ra * ra - t * t; if (h2 < 0) continue;
        const h = Math.sqrt(h2), px = a.x + (ex * t) / d, py = a.y + (ey * t) / d;
        offer(px - (ey * h) / d, py + (ex * h) / d); offer(px + (ey * h) / d, py - (ex * h) / d);
      }
    }
    placed.push({ ...m, x: bx, y: by });
  }
  const left = Math.min(...placed.map((p) => p.x - p.r)), right = Math.max(...placed.map((p) => p.x + p.r));
  return { marks: placed, left, width: right - left, height: Math.max(...placed.map((p) => p.y + p.r)) };
}

/** Groups on shelves. `groups` = [{ name, marks }]. Returns the marks with x and y (downwards), the lines with their names
 *  and the height used. Without `inOrder` the high heaps come first, so that a row is even. Of three shapes of heap the one
 *  that needs the least height is taken. */
export function shelves(groups, width, { inOrder = false, label = 34, gap = 20, letter = 7.9, top = 6 } = {}) {
  let best = null;
  for (const flat of [1, 0.8, 0.62]) {
    const list = groups.map((g) => { let f = flat, h = heap(g.marks, f); while (h.width > width && f > 0.2) { f *= 0.8; h = heap(g.marks, f); } return { name: g.name, ...h, w: Math.max(h.width, Math.min(width, g.name.length * letter + 30)) }; });
    if (!inOrder) list.sort((a, b) => b.height - a.height || b.marks.length - a.marks.length);
    const rows = [];
    for (const g of list) { const r = rows.at(-1); if (r && r.w + gap + g.w <= width) { r.list.push(g); r.w += gap + g.w; } else rows.push({ w: g.w, list: [g] }); }
    const height = rows.reduce((n, r) => n + Math.max(...r.list.map((g) => g.height)) + label, top);
    if (!best || height < best.height - 12) best = { rows, height };
  }
  let y = top; const marks = [], lines = [];
  best.rows.forEach((r, i) => {
    const alone = best.rows.length === 1, last = i === best.rows.length - 1 && !alone, add = last ? Math.min(8, (width - r.w) / r.list.length) : Math.min((width - r.w) / r.list.length, 60);
    let x = 0; y += Math.max(...r.list.map((g) => g.height));
    for (const g of r.list) {
      const w = g.w + add, mid = x + w / 2 - (g.left + g.width / 2);
      for (const m of g.marks) marks.push({ ...m, x: mid + m.x, y: y - m.y });
      lines.push({ name: g.name, count: g.marks.length, x, y, w }); x += w + gap;
    }
    y += label;
  });
  return { marks, lines, height: y };
}

/** All marks side by side, from the largest number of cells to the smallest; the marks without a number come last. */
export function lineUp(all, width, { label = 34, gap = 5, top = 6 } = {}) {
  const wide = (m) => (m.square ? m.s : m.s), list = all.filter((m) => m.cells).sort((a, b) => b.cells - a.cells), open = all.filter((m) => !m.cells), rows = [];
  for (const m of list) { const r = rows.at(-1); if (r && r.w + gap + wide(m) <= width) { r.list.push(m); r.w += gap + wide(m); } else rows.push({ w: wide(m), list: [m] }); }
  let y = top; const marks = [], lines = [], num = (n) => n.toLocaleString('en-US');
  rows.forEach((r, i) => {
    const last = i === rows.length - 1, add = last || r.list.length < 2 ? 0 : (width - r.w) / (r.list.length - 1); let x = 0;
    y += Math.max(...r.list.map((m) => m.s));
    for (const m of r.list) { marks.push({ ...m, x: x + wide(m) / 2, y: y - m.s / 2 }); x += wide(m) + gap + add; }
    lines.push({ name: `${num(r.list[0].cells)} to ${num(r.list.at(-1).cells)}`, x: 0, y, w: last ? Math.max(x, 130) : width }); y += label;
  });
  if (open.length) {
    const step = open[0].s + gap, end = lines.at(-1), free = width - end.w - 28, one = open.length * step;
    if (free < one) { y += open[0].s; } const x0 = free < one ? 0 : end.w + 28, y0 = free < one ? y : end.y, n = Math.floor(width / step);
    open.forEach((m, i) => marks.push({ ...m, x: x0 + (i % n) * step + m.s / 2, y: y0 - m.s / 2 - Math.floor(i / n) * step }));
    lines.push({ name: 'Not reported', count: open.length, x: x0, y: y0, w: Math.min(one, width) }); if (free < one) y += label;
  }
  return { marks, lines, height: y };
}
