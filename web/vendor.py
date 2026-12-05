"""Copies KaTeX and the Literata and Source Sans 3 web fonts into docs/vendor/, so that the explorer
runs without a network connection. The packages are fetched with `npm pack` at pinned versions.

usage: python3 web/vendor.py"""
import pathlib
import shutil
import subprocess
import tarfile
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / 'docs' / 'vendor'
PKGS = {'katex': '0.16.11', '@fontsource-variable/literata': '5.3.0', '@fontsource-variable/source-sans-3': '5.3.1'}
FONTS = {'@fontsource-variable/literata': ['literata-{s}-opsz-normal.woff2', 'literata-{s}-opsz-italic.woff2'],
         '@fontsource-variable/source-sans-3': ['source-sans-3-{s}-wght-normal.woff2', 'source-sans-3-{s}-wght-italic.woff2']}
SUBSETS = ['latin', 'greek']


def unpack(name, version, tmp):
    tgz = subprocess.run(['npm', 'pack', '-q', f'{name}@{version}'], cwd=tmp, check=True,
                         capture_output=True, text=True).stdout.strip().splitlines()[-1]
    return tarfile.open(pathlib.Path(tmp) / tgz)


def take(tar, member, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(tar.extractfile('package/' + member).read())


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    with tempfile.TemporaryDirectory() as tmp:
        t = unpack('katex', PKGS['katex'], tmp)
        for f in ['dist/katex.min.css', 'dist/katex.min.js', 'LICENSE']:
            take(t, f, OUT / 'katex' / pathlib.Path(f).name)
        for m in t.getnames():
            if m.startswith('package/dist/fonts/') and m.endswith('.woff2'):
                take(t, m[len('package/'):], OUT / 'katex' / 'fonts' / pathlib.Path(m).name)
        for pkg, files in FONTS.items():
            t = unpack(pkg, PKGS[pkg], tmp)
            for f in files:
                for s in SUBSETS:
                    take(t, 'files/' + f.format(s=s), OUT / 'fonts' / f.format(s=s))
            take(t, 'LICENSE', OUT / 'fonts' / ('LICENSE-' + pkg.split('/')[1] + '.txt'))
    n = sum(1 for _ in OUT.rglob('*') if _.is_file())
    print(f'wrote {n} files to {OUT}')


if __name__ == '__main__':
    main()
