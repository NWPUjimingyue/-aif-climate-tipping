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

// The trades of the universality tests (Sec. S6 and Table S3 of the SM)
const logitHost = (G, D, pc) => { const r = D / 2 + Math.log(pc / (1 - pc)) / G, mp = 0.5 + D / 2, mm = 0.5 - D / 2;
  return m.makeTrade({ type: 'logit', lp: x => [G * (r - Math.abs(x - mp)), G * (r - Math.abs(x - mm))], bracket: [mm, mp], sym: true, budget: true }); };
const S6 = [['logit G=20 pc=0.90', logitHost(20, 0.4, 0.9), [[12, 1.395], [20, 1.333], [50, 1.282], [200, 1.258]]],
  ['logit G=8 pc=0.90', logitHost(8, 0.6, 0.9), [[16, 1.356], [64, 1.275]]], ['logit G=60 pc=0.90', logitHost(60, 0.2, 0.9), [[32, 1.301], [128, 1.262]]],
  ['logit G=20 pc=0.95', logitHost(20, 0.4, 0.95), [[10, 1.250], [16, 1.194], [64, 1.131]]], ['probit pc=0.95', m.probitHost(20, 0.4, 0.95), [[128, 1.334], [512, 1.323]]],
  ['allowance sale', m.allowanceSale(20, 100, 0.3, 0.9), [[4, 0.822], [8, 0.612], [20, 0.531]]]];
let worst = 0;
for (const [name, T, rows] of S6) {
  const dev = rows.map(([lam, K]) => Math.abs(T.K(lam) - K)); worst = Math.max(worst, ...dev);
  console.log('%s: K(lambda) %s  [Table S3 %s]', name, rows.map(([lam]) => T.K(lam).toFixed(3)).join(' '), rows.map(r => r[1].toFixed(3)).join(' '));
}
console.log('largest deviation from the K column of Table S3: %s', worst.toFixed(4));
const pr = m.probitHost(20, 0.4, 0.9), pr95 = S6[4][1], ga = m.gaussHost(0.5, 0.4, 0.9), sa = S6[5][1], as = m.asymHost(14, 20, 0.33, 0.31, 0.4);
console.log('probit: lams %s at pc=0.90 [1.522], %s at pc=0.95 [1.320], lama %s [50.5]', pr.lams.toFixed(3), pr95.lams.toFixed(3), pr95.lama.toFixed(1));
console.log('Gaussian: p0 %s [0.975], lams = Kinf %s [1.905] > Ka(0.9) %s [1.442], lama %s [inf]', ga.p0.toFixed(3), ga.Kinf.toFixed(3), ga.Ka.toFixed(3), ga.lama);
console.log('sale: c+ %s [0.410], c- %s [0.322], wc %s [0.833], lams %s [1.626], Kinf %s [0.488], lamc %s [3.88], K(lamc) %s [0.840]',
  sa.cp.toFixed(3), sa.cm.toFixed(3), sa.wc.toFixed(3), sa.lams.toFixed(3), sa.Kinf.toFixed(3), sa.lamc.toFixed(2), sa.K(sa.lamc).toFixed(3));
console.log('asymmetric host: pc %s, lams %s = 1/(2pc-1) %s', as.pc.toFixed(4), as.lams.toFixed(4), (1 / (2 * as.pc - 1)).toFixed(4));
// learning probability from a small deviation, as universal_sim.p_learn (type +, trapped below 1e-13, learned beyond |l| = 9)
function pLearn(T, lam, u0, n, seed) {
  const pol = m.makePolicy(T, 'std', lam), rng = m.mulberry32(seed); let c = 0;
  for (let k = 0; k < n; k++) {
    let l = T.lc + u0;
    for (let t = 0; t < 200000; t++) {
      const y = pol(l, rng), [up] = T.u(y); l += T.inc(y, rng() < m.sig(up) ? 1 : 0);
      if (Math.abs(l - T.lc) < 1e-13) break; if (Math.abs(l) > 9) { c++; break; }
    }
  }
  return c / n;
}
t0 = Date.now();
for (const [name, T, lam, u0, n, ref] of [['logit G=20', S6[0][1], 20, 1e-2, 20000, 0.1173], ['probit pc=0.95', pr95, 128, 1e-2, 4000, 0.5703], ['allowance sale', sa, 8, 1e-2, 40000, 0.0099]]) {
  const P = pLearn(T, lam, u0, n, 99), se = Math.sqrt(P * (1 - P) / n);
  console.log('learning probability %s, lambda = %d, dl0 = %s: %s +- %s  [stored %s]', name, lam, u0, P.toFixed(4), se.toFixed(4), ref);
}
console.log('trade learning sims in %d ms', Date.now() - t0);
