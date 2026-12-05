"""Builds the single-file page docs/index.html from src/page.html, src/model.js and src/climate.json."""
import pathlib, sys
here = pathlib.Path(__file__).resolve().parent
out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent / 'docs' / 'index.html'
page = (here / 'src/page.html').read_text(encoding='utf-8')
page = page.replace('/*MODEL*/', (here / 'src/model.js').read_text(encoding='utf-8'))
page = page.replace('/*CLIMATE*/', (here / 'src/climate.json').read_text(encoding='utf-8').strip())
out.write_text(page, encoding='utf-8')
print('wrote', out, len(page), 'bytes')
