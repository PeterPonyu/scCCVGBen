/* Templates: html`…` escapes every value, except what is html already. Lists are joined; null and false print nothing. */
export const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
class Html extends String {}
export const raw = (s) => new Html(s);
const put = (v) => (v == null || v === false ? '' : Array.isArray(v) ? v.map(put).join('') : v instanceof Html ? String(v) : esc(v));
export const html = (parts, ...values) => raw(parts.reduce((out, p, i) => out + p + (i < values.length ? put(values[i]) : ''), ''));
