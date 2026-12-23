/* The card of one record, as HTML. The generator writes it on the record pages; field.js opens the same card beside the marks. */
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

/** a name inside a sentence: "bone marrow", but "PBMC" and "T cell" */
export const low = (s) => (/^[A-Z][a-z]/.test(s) ? s[0].toLowerCase() + s.slice(1) : s);
/** organism and tissue inside a sentence: "human retina", but "human, tissue unknown" and "human, other tissue" */
export const sample = (organism, tissue) => low(organism) + ({ Unknown: ', tissue unknown', Other: ', other tissue' }[tissue] || ` ${low(tissue)}`);

/** `facts` is a list of [label, html, wide]; `links` a list of [text, address, "main" for the black button]. Labels and texts are escaped here, `facts[1]` is html. */
export function card({ kind, square = false, name, lead, facts, links = [], extra = '' }, level = 2) {
  const well = kind === 'data' ? `<span${square ? ' data-kind="simulated"' : ''}><i class="f-well${square ? ' is-square' : ''}"></i></span>` : '';
  return `<article class="c-card" data-kind="${kind}"><h${level}>${well}${esc(name).replaceAll('_', '_<wbr>')}</h${level}><p class="c-lead">${esc(lead)}</p>${extra}
<dl class="c-facts">${facts.map(([label, value, wide]) => `<div${wide ? ' class="is-wide"' : ''}><dt>${esc(label)}</dt><dd>${value}</dd></div>`).join('')}</dl>
<div class="f-row">${links.map(([text, to, main]) => `<a class="f-btn${main ? '' : ' is-quiet'}" href="${esc(to)}">${esc(text)}</a>`).join('')}</div></article>`;
}

/** The same card from a row of the table: the columns become the facts. */
export function cardOfRow(tr, atlas) {
  const head = [...tr.closest('table').tHead.rows[0].cells].map((th) => th.textContent.trim()), link = tr.querySelector('.is-id a'), main = tr.querySelector('.is-main'), source = main.querySelector('span');
  const facts = [...tr.cells].flatMap((td, i) => (td.matches('.is-id,.is-main') || /^–?$/.test(td.textContent.trim()) ? [] : [[head[i], td.innerHTML]]));
  if (source) facts.push(['Source name in GEO', source.innerHTML, true]);
  const geo = tr.dataset.geo, links = [['Full card', link.href], ['Atlas page', `${atlas}datasets/${tr.id.toLowerCase()}/`]];
  if (geo) links.unshift([`Open in ${geo.includes('ebi.ac.uk') ? 'ENA' : 'GEO'}`, geo, 'main']);
  return card({ kind: 'data', square: tr.dataset.a === 'ATAC', name: tr.id, lead: main.firstChild.textContent.trim(), facts, links });
}
