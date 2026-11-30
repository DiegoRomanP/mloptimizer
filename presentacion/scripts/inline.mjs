// Empaqueta dist/ en un solo presentacion.html: CSS, JS y fuentes (base64) en línea.
// Se abre con doble clic, sin servidor ni red. Uso: npm run single
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const DIST = 'dist';
const OUT = 'presentacion.html';
const read = (href) => readFileSync(join(DIST, href.replace(/^\//, '')));

let html = readFileSync(join(DIST, 'index.html'), 'utf8');

// Solo latín y latín extendido: el deck está en español y el resto de subconjuntos sobra
const dropSubsets = /@font-face\{[^}]*?(cyrillic|greek|vietnamese)[^}]*\}/g;
const fontsInline = (css) =>
  css.replace(dropSubsets, '').replace(/url\((\/_astro\/[^)]+\.woff2)\)/g,
    (_, href) => `url(data:font/woff2;base64,${read(href).toString('base64')})`);

html = html.replace(/<link rel="stylesheet" href="([^"]+)"[^>]*>/g,
  (_, href) => `<style>${fontsInline(read(href).toString('utf8'))}</style>`);
html = html.replace(/<script type="module" src="([^"]+)"><\/script>/g,
  (_, href) => `<script type="module">${read(href).toString('utf8').replace(/<\/script/gi, '<\\/script')}</script>`);

const left = html.match(/(src|href)="\/_astro\/[^"]+"/g);
if (left) throw new Error(`Quedaron recursos sin incrustar: ${left.join(', ')}`);
writeFileSync(OUT, html);
console.log(`${OUT}: ${(Buffer.byteLength(html) / 1024).toFixed(0)} KB`);
