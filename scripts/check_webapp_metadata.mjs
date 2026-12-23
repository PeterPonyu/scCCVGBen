// Checks the built cards site (webapp/out): head data of the start page, one page and one sitemap entry for every record, no private address.
import { existsSync, readFileSync } from 'node:fs';

const out = new URL('../webapp/out/', import.meta.url), SITE = 'https://peterponyu.github.io/scccvgben-next/';
const read = (path) => readFileSync(new URL(path, out), 'utf8');
const data = (name) => JSON.parse(readFileSync(new URL(`../site/data/${name}.json`, import.meta.url), 'utf8'));
const faults = [];

const home = read('index.html');
for (const token of [SITE, 'name="robots" content="index, follow"', 'property="og:url"', 'PeterPonyu/scCCVGBen', 'PeterPonyu/scccvgben-next']) {
  if (!home.includes(token)) faults.push(`the start page lacks ${token}`);
}

const names = (groups) => Object.values(groups).flat().map((m) => m.name);
const paths = [
  '', 'datasets/', 'methods/', 'metrics/', 'resource-integration/', 'supplementary-figure/',
  ...data('datasets').map((d) => `datasets/${d.id}/`),
  ...names(data('methods')).map((name) => `methods/${name}/`),
  ...names(data('metrics')).map((name) => `metrics/${name}/`),
];
const sitemap = existsSync(new URL('sitemap.xml', out)) ? read('sitemap.xml') : '';
for (const path of paths) {
  if (!sitemap.includes(`<loc>${SITE}${path}</loc>`)) faults.push(`sitemap.xml lacks ${path || 'the start page'}`);
  if (!existsSync(new URL(`${path}index.html`, out))) { faults.push(`no page ${path}`); continue; }
  if (/localhost|127\.0\.0\.1|file:\/|\/home\//i.test(read(`${path}index.html`))) faults.push(`a private address on ${path}`);
}

if (faults.length) {
  console.error(faults.map((f) => `- ${f}`).join('\n'));
  process.exitCode = 1;
} else {
  console.log(`${paths.length} pages in order`);
}
