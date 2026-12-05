// Model of the Letter (symmetric logit host), the three buyers' policies, and the simulation.
// Convention: l = log odds of the type +, whose preferred terms are m+ = (1 + Delta)/2.
// Terms are stored as y = x - 1/2, so that the tiny offsets near the compromise keep their digits.
const LN2 = Math.LN2;
const sig = z => z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
const logsig = z => z >= 0 ? -Math.log1p(Math.exp(-z)) : z - Math.log1p(Math.exp(z));
const Hb = p => (p <= 0 || p >= 1) ? 0 : -(p * Math.log(p) + (1 - p) * Math.log1p(-p));
// information of a belief with log odds l: D_KL[q || 1/2] = ln 2 - h(sigma(l)), accurate near l = 0
function infoL(l) {
  const m = Math.tanh(0.5 * l), a = Math.abs(m);
  if (a < 1e-3) { const m2 = m * m; return m2 * (0.5 + m2 * (1 / 12 + m2 / 30)); }
  if (a >= 1) return LN2;
  return 0.5 * ((1 + m) * Math.log1p(m) + (1 - m) * Math.log1p(-m));
}
function mulberry32(a) {
  return function () {
    a |= 0; a = a + 0x6D2B79F5 | 0;
    let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}
function gauss(rng) {
  let u = 0; while (u === 0) u = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

function makeModel(G, r, D, alpha) {
  const M = { G, r, D, alpha };
  M.u0 = G * (r - D / 2);
  M.pc = sig(M.u0);
  M.pmax = sig(G * r);
  // logits of acceptance by the types + and - at terms y
  M.u = y => Math.abs(y) <= D / 2 ? [M.u0 + G * y, M.u0 - G * y]
    : [G * (r - Math.abs(y - D / 2)), G * (r - Math.abs(y + D / 2))];
  const s = M.pc, d3 = -s * (1 - s) * (1 - 2 * s);
  // change of l after the response a (Eq. 2); a Taylor series keeps precision at tiny |y|
  M.inc = (y, a) => {
    const e = G * y;
    if (Math.abs(y) <= D / 2 && Math.abs(e) < 1e-4)
      return a ? 2 * e * (1 - s) + e * e * e * d3 / 3 : -2 * e * s + e * e * e * d3 / 3;
    const [up, um] = M.u(y);
    return a ? logsig(up) - logsig(um) : logsig(-up) - logsig(-um);
  };
  // critical precision, Eq. (4): max over x of I_{1/2}(x) / (pc - pbar_{1/2}(x))
  let best = -Infinity, ybest = 0;
  for (let i = 1; i <= 5000; i++) {
    const y = 0.5 * i / 5000, [up, um] = M.u(y), pp = sig(up), pm = sig(um), pb = 0.5 * (pp + pm);
    const I = Hb(pb) - 0.5 * Hb(pp) - 0.5 * Hb(pm), dd = s - pb;
    if (dd > 1e-10 && I / dd > best) { best = I / dd; ybest = y; }
  }
  M.lamc = best; M.yc = ybest;
  M.lams = s > 0.5 ? 1 / (2 * s - 1) : Infinity;
  M.Kinf = s > 0.5 ? 1 / (2 * s - 1) : Infinity;
  M.Ka = Ka(s);
  const Ta = 2 * s - 1 - 1 / M.Ka;
  M.lama = Ta > 0 ? 1 / Ta : Infinity;
  return M;
}
// loop gain of the standard buyer on the compromise branch, Eq. (10) with K_inf = lambda_s
const Kof = (lam, pc) => { const d = lam * (2 * pc - 1) - 1; return d > 0 ? lam / d : Infinity; };
const Lam = (K, p) => p * Math.log(Math.abs(1 + K * (1 - p))) + (1 - p) * Math.log(Math.abs(1 - K * p));
function Ka(p) {               // single zero of Lambda for K > 1/p
  let lo = 1 / p + 1e-12, hi = 1 / p + 1;
  while (Lam(hi, p) < 0 && hi < 1e6) hi *= 2;
  for (let i = 0; i < 200; i++) { const m = 0.5 * (lo + hi); if (Lam(m, p) < 0) lo = m; else hi = m; }
  return 0.5 * (lo + hi);
}
function nuOf(K, p) {          // learning exponent, Eq. (9); 0 when there is no attractor
  if (!isFinite(K) || Lam(K, p) >= 0) return 0;
  if (K < 1 / p) return 1;
  const f = v => p * Math.abs(1 + K * (1 - p)) ** v + (1 - p) * Math.abs(1 - K * p) ** v - 1;
  let lo = 1e-9, hi = 1;
  for (let i = 0; i < 100; i++) { const m = 0.5 * (lo + hi); if (f(m) < 0) lo = m; else hi = m; }
  return 0.5 * (lo + hi);
}

// one-step objective of each buyer at belief l and terms y
function objective(M, kind, lam, l) {
  const w = sig(l);
  return y => {
    const [up, um] = M.u(y), pp = sig(up), pm = sig(um), pb = w * pp + (1 - w) * pm;
    if (kind === 'prag') return -pb;
    if (kind === 'std') return -lam * pb - (Hb(pb) - w * Hb(pp) - (1 - w) * Hb(pm));
    const i1 = infoL(l + M.inc(y, 1)), i0 = infoL(l + M.inc(y, 0));   // ergodic, Eq. (11)
    if (i1 <= 0 || i0 <= 0) return Infinity;
    return -lam * pb - (pb * Math.log(i1) + (1 - pb) * Math.log(i0));
  };
}
function argmin(f) {           // global grid, then golden section inside the best cell
  const n = 1200;
  let jb = 0, fb = Infinity;
  for (let j = 0; j <= n; j++) { const v = f(-0.5 + j / n); if (v < fb) { fb = v; jb = j; } }
  let a = -0.5 + Math.max(0, jb - 1) / n, b = -0.5 + Math.min(n, jb + 1) / n;
  const g = (Math.sqrt(5) - 1) / 2;
  let c = b - g * (b - a), d = a + g * (b - a), fc = f(c), fd = f(d);
  for (let k = 0; k < 60; k++) {
    if (fc < fd) { b = d; d = c; fd = fc; c = b - g * (b - a); fc = f(c); }
    else { a = c; c = d; fc = fd; d = a + g * (b - a); fd = f(d); }
  }
  const y = 0.5 * (a + b), yg = -0.5 + jb / n;
  return f(y) <= fb ? y : yg;
}
// policy tabulated on a log-spaced grid of l > 0; y(-l) = -y(l) by the symmetry of the host
function makePolicy(M, kind, lam) {
  const n = 320, lmin = 1e-4, lmax = 40, L = Math.log(lmax / lmin);
  const ys = new Float64Array(n);
  for (let i = 0; i < n; i++) ys[i] = argmin(objective(M, kind, lam, lmin * Math.exp(L * i / (n - 1))));
  const s = M.pc;
  const g = kind === 'prag' ? (s > 0.5 ? 1 / (2 * M.G * (2 * s - 1)) : NaN)
    : kind === 'std' && lam * (2 * s - 1) > 1 ? lam / (2 * M.G * (lam * (2 * s - 1) - 1)) : NaN;
  const onBranch = kind !== 'erg' && Math.abs(ys[0]) < 0.05 && isFinite(g);
  const pol = (l, rng) => {
    const a = Math.abs(l);
    let sg = l > 0 ? 1 : l < 0 ? -1 : (rng() < 0.5 ? 1 : -1);
    if (a < lmin) return onBranch ? g * l : sg * ys[0];   // exact linear response below the grid
    if (a >= lmax) return sg * ys[n - 1];
    const t = Math.log(a / lmin) / L * (n - 1), k = Math.min(n - 2, Math.floor(t)), f = t - k;
    const y0 = ys[k], y1 = ys[k + 1];
    return sg * (Math.abs(y1 - y0) > 1e-3 ? (f < 0.5 ? y0 : y1) : y0 + f * (y1 - y0));
  };
  pol.kind = kind; pol.lam = lam; pol.onBranch = onBranch; pol.y0 = ys[0];
  return pol;
}

// runs: independent buyers; types drawn evenly; l0 ~ N(0, s0) or +-l0 with random sign
function simulate(M, pol, o) {
  const rng = mulberry32(o.seed >>> 0), R = o.runs, N = o.N, a = M.alpha;
  const E = new Float64Array(R), learned = new Uint8Array(R);
  const info = o.info ? new Float64Array((N + 1) * R) : null;
  const cumI = o.info ? new Float64Array(N + 1) : null;
  const paths = [];
  for (let k = 0; k < R; k++) {
    const th = rng() < 0.5 ? 1 : -1;
    let l = o.l0 != null ? (rng() < 0.5 ? o.l0 : -o.l0) : o.s0 * gauss(rng);
    let e = 0, acc = infoL(l);
    const path = k < (o.paths || 0) ? new Float32Array(N + 1) : null;
    for (let t = 0; t < N; t++) {
      if (info) { info[t * R + k] = infoL(l); cumI[t] += acc; }
      if (path) path[t] = sig(th * l);
      const y = pol(l, rng), [up, um] = M.u(y);
      if (info) {   // epistemic value I_w(x) of this contract, accumulated along the run
        const w = sig(l), pp = sig(up), pm = sig(um), pb = w * pp + (1 - w) * pm;
        acc += Hb(pb) - w * Hb(pp) - (1 - w) * Hb(pm);
      }
      const acc1 = rng() < sig(th > 0 ? up : um) ? 1 : 0;
      if (Math.abs(l) < 60) l += M.inc(y, acc1);
      e += 1 - a * acc1;
    }
    if (info) { info[N * R + k] = infoL(l); cumI[N] += acc; }
    if (path) { path[N] = sig(th * l); paths.push(path); }
    E[k] = e; learned[k] = th * l > 5 ? 1 : 0;
  }
  if (cumI) for (let t = 0; t <= N; t++) cumI[t] /= R;
  return { E, learned, info, cumI, paths, R, N };
}
const survival = (sim, b) => { let c = 0; const B = b * sim.N + 1e-9; for (const e of sim.E) if (e <= B) c++; return c / sim.R; };
function survivalInformed(M, N, b) {     // k acceptances ~ Bin(N, pmax); survive if N - alpha k <= bN
  const p = M.pmax, kmin = Math.ceil((N - b * N - 1e-9) / M.alpha);
  let lf = [0]; for (let i = 1; i <= N; i++) lf[i] = lf[i - 1] + Math.log(i);
  let s = 0;
  for (let k = Math.max(0, kmin); k <= N; k++) s += Math.exp(lf[N] - lf[k] - lf[N - k] + k * Math.log(p) + (N - k) * Math.log1p(-p));
  return Math.min(1, s);
}
if (typeof module !== 'undefined') module.exports = { sig, infoL, makeModel, Kof, Lam, Ka, nuOf, objective, makePolicy, simulate, survival, survivalInformed, mulberry32 };
