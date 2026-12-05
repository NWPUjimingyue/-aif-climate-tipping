// Builds the Windows program from the explorer in docs/:
//   npm install && node build.mjs   ->   dist/Ignorance-Attractor-Explorer-<version>-win-x64.zip
// Run python3 web/vendor.py, web/make_icons.py and web/build.py first.
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { packager } from '@electron/packager';
import * as ResEdit from 'resedit';
import * as PELibrary from 'pe-library';

const here = path.dirname(fileURLToPath(import.meta.url));
const pkg = JSON.parse(fs.readFileSync(path.join(here, 'package.json'), 'utf8'));
const name = pkg.productName, version = pkg.version;

// the page, its fonts and icons; the service worker is for the web version only
fs.rmSync(path.join(here, 'app'), { recursive: true, force: true });
fs.cpSync(path.join(here, '..', 'docs'), path.join(here, 'app'), { recursive: true, filter: s => !s.endsWith('sw.js') });

const [dir] = await packager({
  dir: here, name, platform: process.env.PLATFORM || 'win32', arch: 'x64', electronVersion: pkg.devDependencies.electron,
  out: path.join(here, 'dist'), overwrite: true, asar: true, prune: true, appVersion: version,
  appCopyright: 'Copyright 2026 Mingyue Ji and Hui Xing, MIT License',
  ignore: [/^\/dist($|\/)/, /^\/build\.mjs$/, /^\/icon\.ico$/, /^\/README\.txt$/],
});

// icon and version information of the executable, written without Windows tools
if (process.env.PLATFORM === 'linux') { console.log('linux test build in', dir); process.exit(0); }
const exePath = path.join(dir, name + '.exe');
const exe = PELibrary.NtExecutable.from(fs.readFileSync(exePath), { ignoreCert: true });
const res = PELibrary.NtExecutableResource.from(exe);
const ico = ResEdit.Data.IconFile.from(fs.readFileSync(path.join(here, 'icon.ico')));
const groups = ResEdit.Resource.IconGroupEntry.fromEntries(res.entries);
const gid = groups.length ? groups[0].id : 1, glang = groups.length ? groups[0].lang : 1033;
ResEdit.Resource.IconGroupEntry.replaceIconsForResource(res.entries, gid, glang, ico.icons.map(i => i.data));
const vi = ResEdit.Resource.VersionInfo.fromEntries(res.entries)[0];
const [a, b, c] = version.split('.').map(Number);
vi.setStringValues({ lang: 1033, codepage: 1200 }, {
  FileDescription: name, ProductName: name, CompanyName: 'Mingyue Ji and Hui Xing', LegalCopyright: 'Copyright 2026 Mingyue Ji and Hui Xing, MIT License',
  OriginalFilename: name + '.exe', InternalName: name, FileVersion: version, ProductVersion: version,
});
vi.setFileVersion(a, b, c, 0, 1033); vi.setProductVersion(a, b, c, 0, 1033);
vi.outputToResourceEntries(res.entries);
res.outputResource(exe);
fs.writeFileSync(exePath, Buffer.from(exe.generate()));

// interface languages of the runtime: English and Chinese
for (const f of fs.readdirSync(path.join(dir, 'locales'))) if (!['en-US.pak', 'zh-CN.pak', 'zh-TW.pak'].includes(f)) fs.rmSync(path.join(dir, 'locales', f));
fs.copyFileSync(path.join(here, 'README.txt'), path.join(dir, 'README.txt'));
const zip = `Ignorance-Attractor-Explorer-${version}-win-x64.zip`;
fs.rmSync(path.join(here, 'dist', zip), { force: true });
execFileSync('zip', ['-q', '-9', '-r', '-X', zip, path.basename(dir)], { cwd: path.join(here, 'dist') });
console.log('wrote', path.join('dist', zip), (fs.statSync(path.join(here, 'dist', zip)).size / 1e6).toFixed(1), 'MB');
