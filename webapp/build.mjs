/* Builds the cards site into out/: node build.mjs. With --serve it also shows the site on http://localhost:3000 and builds again
   when a page is opened. The base path comes from NEXT_PUBLIC_BASE_PATH ("/scccvgben-next" on GitHub Pages, empty at the root). */
import { execFileSync } from 'node:child_process';
import { cpSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { fileURLToPath } from 'node:url';
import { pages, lostPages, SITE } from './src/pages.mjs';

const here = (p) => fileURLToPath(new URL(p, import.meta.url)), out = here('out/');

mkdirSync(out, { recursive: true });
for (const name of readdirSync(out)) rmSync(out + name, { recursive: true });
for (const from of ['public/', 'src/client/']) cpSync(here(from), out, { recursive: true });
cpSync(here('../site/static/kit/'), `${out}kit/`, { recursive: true });                  // the look and the drawing of the cell graphs are those of the atlas
cpSync(here('../site/static/graphs.js'), `${out}graphs.js`);
for (const { path, file = `${path}index.html`, html } of [...pages, ...lostPages]) {
  mkdirSync(out + path, { recursive: true });
  writeFileSync(out + file, html);
}
writeFileSync(`${out}robots.txt`, `User-Agent: *\nAllow: /\n\nSitemap: ${SITE}sitemap.xml\n`);
writeFileSync(`${out}sitemap.xml`, `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${pages.map((p) => `<url><loc>${encodeURI(SITE + p.path)}</loc></url>`).join('\n')}
</urlset>
`);
console.log(`${pages.length} pages in ${out}`);

if (process.argv.includes('--serve')) {
  const types = { html: 'text/html; charset=utf-8', css: 'text/css', js: 'text/javascript', svg: 'image/svg+xml', png: 'image/png', woff2: 'font/woff2', xml: 'text/xml', txt: 'text/plain' };
  const base = process.env.NEXT_PUBLIC_BASE_PATH || '';
  createServer((req, res) => {
    const path = decodeURIComponent(new URL(req.url || '/', 'http://localhost').pathname).slice(base.length).replace(/^\/+/, '');
    const file = path === '' || path.endsWith('/') ? `${path}index.html` : path;
    const send = (name, status) => { res.writeHead(status, { 'content-type': types[name.split('.').pop() || ''] || 'application/octet-stream' }); res.end(readFileSync(out + name)); };
    try {
      if (file.endsWith('.html')) execFileSync(process.execPath, [here('build.mjs')], { stdio: 'inherit' });
      if (file.split('/').includes('..')) throw new Error('outside');
      send(file, 200);
    } catch { send('404.html', 404); }
  }).listen(3000, 'localhost', () => console.log(`http://localhost:3000${base}/`));
}
