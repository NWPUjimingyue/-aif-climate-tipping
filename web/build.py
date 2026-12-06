"""Builds the explorer into docs/: index.html from src/app.html with src/model.js and src/climate.json
inlined, the web app manifest, and the service worker that keeps every file for offline use.
Run web/vendor.py (KaTeX and fonts) and web/make_icons.py (icons) once before.

usage: python3 web/build.py"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
DOCS = HERE.parent / 'docs'
VERSION = '1.6.0'


def main():
    page = (HERE / 'src/app.html').read_text(encoding='utf-8')
    page = page.replace('/*MODEL*/', (HERE / 'src/model.js').read_text(encoding='utf-8'))
    page = page.replace('/*CLIMATE*/', (HERE / 'src/climate.json').read_text(encoding='utf-8').strip())
    page = page.replace('/*CONTEXT*/', (HERE / 'src/context.json').read_text(encoding='utf-8').strip())
    (DOCS / 'index.html').write_text(page, encoding='utf-8')
    manifest = {
        'name': 'Ignorance attractor explorer', 'short_name': 'AIF explorer',
        'description': 'Interactive companion to the Letter on ergodicity breaking of active inference in carbon trading.',
        'start_url': './', 'scope': './', 'display': 'standalone', 'background_color': '#eef1f5', 'theme_color': '#16324f',
        'icons': [{'src': 'icons/icon-192.png', 'sizes': '192x192', 'type': 'image/png'},
                  {'src': 'icons/icon-512.png', 'sizes': '512x512', 'type': 'image/png'},
                  {'src': 'icons/icon-maskable-512.png', 'sizes': '512x512', 'type': 'image/png', 'purpose': 'maskable'}]}
    (DOCS / 'manifest.webmanifest').write_text(json.dumps(manifest, indent=1) + '\n', encoding='utf-8')
    assets = ['./', 'index.html', 'manifest.webmanifest'] + sorted(
        p.relative_to(DOCS).as_posix() for d in ('vendor', 'icons') for p in (DOCS / d).rglob('*')
        if p.is_file() and p.suffix in ('.woff2', '.css', '.js', '.png'))
    sw = f"""// Keeps the explorer available offline: the page is fetched fresh when online, every other file from the cache.
const CACHE = 'aif-explorer-{VERSION}';
const ASSETS = {json.dumps(assets)};
self.addEventListener('install', e => e.waitUntil(caches.open(CACHE).then(c => c.addAll(ASSETS)).then(() => self.skipWaiting())));
self.addEventListener('activate', e => e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim())));
self.addEventListener('fetch', e => {{
  const r = e.request;
  if (r.method !== 'GET' || new URL(r.url).origin !== location.origin) return;
  if (r.mode === 'navigate') {{
    e.respondWith(fetch(r).then(res => {{ const cp = res.clone(); caches.open(CACHE).then(c => c.put('index.html', cp)); return res; }}).catch(() => caches.match('index.html')));
    return;
  }}
  e.respondWith(caches.match(r).then(m => m || fetch(r)));
}});
"""
    (DOCS / 'sw.js').write_text(sw, encoding='utf-8')
    print(f'wrote docs/index.html ({len(page)} bytes), manifest.webmanifest, sw.js with {len(assets)} cached files')


if __name__ == '__main__':
    main()
