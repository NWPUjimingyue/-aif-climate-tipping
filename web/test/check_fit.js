// Recovery test of the map estimator: records of simulated trades with known x_c, p_c and K.
const path = require('path');
const m = require(path.resolve(process.argv[2] || path.join(__dirname, '../src/model.js')));
const cases = [
  ['logit host (Letter), lambda 20', m.makeModel(20, 0.31, 0.4, 0.5), 20],
  ['logit host (Letter), lambda 3', m.makeModel(20, 0.31, 0.4, 0.5), 3],
  ['logit host (Letter), lambda 200', m.makeModel(20, 0.31, 0.4, 0.5), 200],
  ['asymmetric host, lambda 20', m.asymHost(14, 20, 0.33, 0.31, 0.4), 20],
  ['probit host, lambda 20', m.probitHost(20, 0.4, 0.95), 20],
  ['Gaussian host, lambda 20', m.gaussHost(0.5, 0.4, 0.9), 20],
  ['allowance sale, lambda 8', m.allowanceSale(20, 100, 0.3, 0.9), 8],
];
const rows = [];
for (const [name, M, lam] of cases) {
  if (!M.ok) { console.log(name, 'not defined:', M.err); continue; }
  const pol = m.makePolicy(M, 'std', lam), K = M.K(lam), Lt = m.Lam ? m.Lam(K, M.pc) : NaN;
  for (const noise of [0, 1e-6, 1e-5]) {
    const series = [];
    for (let s = 0; s < 30; s++) { const r = m.recordTrade(M, pol, { N: 40, seed: 1000 + s, dl0: Math.pow(10, -3 + 1.5 * ((s * 7) % 10) / 10), noise }); series.push({ x: Array.from(r.x), a: Array.from(r.a) }); }
    const f = m.fitMap(series, { boot: 200, perm: 200 });
    rows.push({ name, noise, n: f.n, xc: [M.xc, f.xc], pc: [M.pc, f.pc, f.abar], K: [K, f.K, f.ci.K], Lam: [Lt, f.Lam, f.ci.Lam], pPerm: f.pPerm, phase: f.phase });
  }
}
const r4 = v => Number.isFinite(v) ? +v.toFixed(4) : v;
for (const r of rows) console.log(`${r.name.padEnd(32)} noise ${String(r.noise).padEnd(6)} n=${r.n}  xc ${r4(r.xc[0])}/${r4(r.xc[1])}  pc ${r4(r.pc[0])}/${r4(r.pc[1])} (freq ${r4(r.pc[2])})  K ${r4(r.K[0])}/${r4(r.K[1])} [${r.K[2].map(r4)}]  Lam ${r4(r.Lam[0])}/${r4(r.Lam[1])} [${r.Lam[2].map(r4)}]  pPerm ${r4(r.pPerm)} ${r.phase}`);
