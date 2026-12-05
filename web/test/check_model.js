// Checks the browser model against the numbers of the Letter and the stored Python results.
const m = require(process.argv[2]);
const M = m.makeModel(20, 0.31, 0.4, 0.5);
const K20 = m.Kof(20, M.pc);
console.log('pc %s lams %s lamc %s Kc %s Ka %s lama %s', M.pc.toFixed(5), M.lams.toFixed(4), M.lamc.toFixed(4),
  m.Kof(M.lamc, M.pc).toFixed(3), M.Ka.toFixed(5), M.lama.toFixed(4));
console.log('K(20) %s Lambda %s nu %s  [Letter: 1.3324, -0.0484, 0.436]', K20.toFixed(4), m.Lam(K20, M.pc).toFixed(4), m.nuOf(K20, M.pc).toFixed(4));
let t0 = Date.now();
const std20 = m.makePolicy(M, 'std', 20), prag = m.makePolicy(M, 'prag', 1), erg20 = m.makePolicy(M, 'erg', 20),
  std14 = m.makePolicy(M, 'std', 1.4), std3 = m.makePolicy(M, 'std', 3);
console.log('5 policy tables in %d ms', Date.now() - t0);
const g = 20 / (2 * 20 * (20 * (2 * M.pc - 1) - 1));
console.log('std20 on branch %s, y(1e-3)/1e-3 = %s vs g = %s', std20.onBranch, (std20(1e-3) / 1e-3).toFixed(5), g.toFixed(5));
console.log('std1.4 on branch %s y0 %s (type test, Letter x = 0.78)', std14.onBranch, std14.y0.toFixed(4));
console.log('erg20 test at ignorance |y| = %s [0.074]', Math.abs(erg20(1e-9, Math.random)).toFixed(4));
t0 = Date.now();
for (const [name, pol, ref] of [['std20', std20, 0.2535], ['prag', prag, 0.1135]]) {
  const s = m.simulate(M, pol, { runs: 20000, N: 1500, s0: 0.1, seed: 7 });
  let c = 0; for (const v of s.learned) c += v;
  console.log('learning probability %s = %s  [stored %s]', name, (c / s.R).toFixed(4), ref);
}
console.log('learning sims in %d ms', Date.now() - t0);
for (const [name, pol, ref] of [['std1.4', std14, 1.0], ['std3', std3, 0.999], ['std20', std20, 0.223], ['prag', prag, 0.111], ['erg20', erg20, 1.0]]) {
  const s = m.simulate(M, pol, { runs: 8000, N: 200, s0: 0.1, seed: 11 });
  console.log('survival b=0.525 N=200 %s = %s  [stored %s]', name, m.survival(s, 0.525).toFixed(3), ref);
}
console.log('informed survival b=0.525:', m.survivalInformed(M, 200, 0.525).toFixed(4));
t0 = Date.now();
const f = m.simulate(M, std20, { runs: 20000, N: 150, l0: 1e-3, seed: 3, info: true });
const fe = m.simulate(M, erg20, { runs: 4000, N: 150, l0: 1e-3, seed: 4, info: true });
const med = (sim, t) => { const a = Array.from(sim.info.subarray(t * sim.R, (t + 1) * sim.R)).sort((x, y) => x - y); return a[a.length >> 1]; };
let mean = 0; for (let k = 0; k < f.R; k++) mean += f.info[150 * f.R + k]; mean /= f.R;
console.log('fan t=150: std median %s [5.4e-14], mean %s [0.0140], I0+sum I %s, erg median %s [0.693]  (%d ms)',
  med(f, 150).toExponential(2), mean.toFixed(4), f.cumI[150].toFixed(4), med(fe, 150).toFixed(3), Date.now() - t0);
