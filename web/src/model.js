// Models of the Letter and of its universality tests (Sec. S6 of the SM), the three buyers' policies,
// and the simulation.
// Convention: l = log odds of the type +. Terms are stored as offsets y = x - x_c from the confounding
// contract x_c, so that the tiny offsets near the confounding contract keep their digits.
// Every model M provides: pc, xc, lc (confounded log odds), wc, ylo, yhi, sym, u(y) -> [logit p+, logit p-],
// inc(y, a) (change of l after response a), R(w, y, p+, p-) (pragmatic value), info(l) (information
// relative to the confounded belief), lams, lamc, Kinf, Ka, lama, K(lam), g(kind, lam), budget, pmaxs.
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
// D_KL[q || q_c] for log odds l and confounded log odds lc, accurate near l = lc
const softplus = z => z > 0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z));
function infoRel(l, lc) {
  const d = l - lc, wc = sig(lc);
  if (Math.abs(d) < 1e-3) { const v = wc * (1 - wc); return d * d * (0.5 * v + d * v * (1 - 2 * wc) / 3 + d * d * v * (1 - 6 * v) / 8); }
  return Math.max(0, sig(l) * d - (softplus(l) - softplus(lc)));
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
// normal distribution: erfc by its positive series below 2 and by a continued fraction above
const SQRTPI = Math.sqrt(Math.PI);
function erfcPos(x) {
  if (x < 2) {
    const x2 = x * x; let t = x, s = x;
    for (let n = 1; n < 200; n++) { t *= 2 * x2 / (2 * n + 1); s += t; if (t < 1e-17 * s) break; }
    return 1 - 2 / SQRTPI * Math.exp(-x2) * s;
  }
  let f = x, C = x, Dd = 0;
  for (let k = 1; k < 400; k++) {
    const a = 0.5 * k; Dd = 1 / (x + a * Dd); C = x + a / C; const del = C * Dd; f *= del;
    if (Math.abs(del - 1) < 1e-16) break;
  }
  return Math.exp(-x * x) / SQRTPI / f;
}
const Phi = z => z < 0 ? 0.5 * erfcPos(-z / Math.SQRT2) : 1 - 0.5 * erfcPos(z / Math.SQRT2);
function logitPhi(z) {               // ln Phi(z) - ln Phi(-z)
  const q = 0.5 * erfcPos(Math.abs(z) / Math.SQRT2), v = Math.log1p(-q) - Math.log(q);
  return z >= 0 ? v : -v;
}
function PhiInv(p) {                 // Newton iterations on Phi
  let z = 0;
  for (let i = 0; i < 100; i++) { const dz = (Phi(z) - p) / (Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI)); z -= dz; if (Math.abs(dz) < 1e-15) break; }
  return z;
}

// ---------------------------------------------------------------- universal functions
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
// loop gain of the standard buyer on the compromise branch of the Letter's host, Eq. (10) with K_inf = lambda_s
const Kof = (lam, pc) => { const d = lam * (2 * pc - 1) - 1; return d > 0 ? lam / d : Infinity; };
// attractor onset from the Curie-Weiss law K = K_inf lam/(lam - lam_s)
const lamaOf = (Kinf, lams, ka) => isFinite(ka) && ka > Kinf ? ka * lams / (ka - Kinf) : Infinity;

// ---------------------------------------------------------------- the host of the Letter
function makeModel(G, r, D, alpha) {
  const M = { type: 'letter', G, r, D, alpha, xc: 0.5, lc: 0, wc: 0.5, ylo: -0.5, yhi: 0.5, sym: true, budget: true };
  M.u0 = G * (r - D / 2);
  M.pc = sig(M.u0);
  M.pmax = sig(G * r); M.pmaxs = [M.pmax, M.pmax];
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
  M.R = (w, y, pp, pm) => w * pp + (1 - w) * pm;
  M.info = infoL;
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
  M.K = lam => Kof(lam, s);
  M.g = (kind, lam) => kind === 'prag' ? (s > 0.5 ? 1 / (2 * G * (2 * s - 1)) : NaN)
    : kind === 'std' && lam * (2 * s - 1) > 1 ? lam / (2 * G * (lam * (2 * s - 1) - 1)) : NaN;
  M.ok = true;
  return M;
}

// ---------------------------------------------------------------- general confounded trades, Sec. S6
// spec: { type, lp: x -> [logit p+, logit p-], revenue: bool, bracket: [a, b], sym, budget }
function makeTrade(spec) {
  const M = { type: spec.type, sym: !!spec.sym, budget: !!spec.budget, alpha: 0.5, ylo: 0, yhi: 1, ok: false };
  const lp = spec.lp, dif = x => { const [a, b] = lp(x); return a - b; };
  let [a, b] = spec.bracket, fa = dif(a), fb = dif(b);
  if (!(fa * fb < 0)) { M.err = 'the two types never accept the same terms'; return M; }
  for (let i = 0; i < 200; i++) { const m = 0.5 * (a + b), fm = dif(m); if (fm === 0) { a = b = m; break; } if (fa * fm < 0) { b = m; fb = fm; } else { a = m; fa = fm; } }
  const xc = 0.5 * (a + b);
  M.xc = xc; M.ylo = -xc; M.yhi = 1 - xc;
  M.u = y => lp(xc + y);
  M.pc = sig(lp(xc)[0]);
  const P = y => { const [u, v] = M.u(y); return [sig(u), sig(v)]; };
  const h = 1e-6, [pp1, pm1] = P(h), [pp0, pm0] = P(-h);
  const dpp = (pp1 - pp0) / (2 * h), dpm = (pm1 - pm0) / (2 * h), D = dpp - dpm;
  M.D = D;
  M.R = spec.revenue ? (w, y, pp, pm) => (xc + y) * (w * pp + (1 - w) * pm) : (w, y, pp, pm) => w * pp + (1 - w) * pm;
  // confounded belief: the pragmatic value is stationary at x_c
  const wc = spec.sym ? 0.5 : spec.revenue ? (-M.pc / xc - dpm) / D : -dpm / D;
  if (!(wc > 0 && wc < 1)) { M.err = 'no belief makes the confounding contract pragmatically optimal'; return M; }
  M.wc = wc; M.lc = Math.log(wc / (1 - wc));
  M.info = l => infoRel(l, M.lc);
  // increments: exact differences of log probabilities, a quadratic Taylor series at tiny offsets
  const d1 = y => { const [u, v] = M.u(y); return logsig(u) - logsig(v); };
  const d0 = y => { const [u, v] = M.u(y); return logsig(-u) - logsig(-v); };
  const s = M.pc, k = 1e-3;
  const c11 = D / s, c01 = -D / (1 - s), c12 = (d1(k) + d1(-k)) / (2 * k * k), c02 = (d0(k) + d0(-k)) / (2 * k * k);
  M.inc = (y, a) => Math.abs(y) < 1e-6 ? (a ? (c11 + c12 * y) * y : (c01 + c02 * y) * y) : (a ? d1(y) : d0(y));
  // curvatures at the confounding contract give K_inf and lambda_s (Sec. S4)
  const Rw = y => { const [p, q] = P(y); return M.R(wc, y, p, q); }, hh = 1e-4;
  const Rxx = (Rw(hh) - 2 * Rw(0) + Rw(-hh)) / (hh * hh);
  const Rxl = wc * (1 - wc) * D * (spec.revenue ? xc : 1);
  const J = wc * (1 - wc) * D * D / (s * (1 - s));
  if (!(Rxx < 0) || !(s > 0.5 || spec.revenue)) { M.err = 'the confounding contract is not a pragmatic optimum'; }
  M.Kinf = D * Rxl / (s * (1 - s) * Math.abs(Rxx));
  M.lams = J / Math.abs(Rxx);
  // critical precision: the confounding contract is the global minimizer at the confounded belief
  let best = -Infinity; const R0 = Rw(0);
  for (let i = 0; i <= 20000; i++) {
    const y = M.ylo + (M.yhi - M.ylo) * i / 20000; if (Math.abs(y) < 1e-6) continue;
    const [p, q] = P(y), pb = wc * p + (1 - wc) * q, I = Hb(pb) - wc * Hb(p) - (1 - wc) * Hb(q), dR = R0 - M.R(wc, y, p, q);
    if (dR > 1e-12 && I / dR > best) best = I / dR;
  }
  M.lamc = M.err ? Infinity : Math.max(best, M.lams);
  M.Ka = s > 0.5 ? Ka(s) : Infinity;
  M.lama = lamaOf(M.Kinf, M.lams, M.Ka);
  M.K = lam => lam > M.lams ? M.Kinf * lam / (lam - M.lams) : Infinity;
  M.g = (kind, lam) => { const K = kind === 'prag' ? M.Kinf : kind === 'std' ? M.K(lam) : NaN; return isFinite(K) ? K * s * (1 - s) / D : NaN; };
  // informed buyer: preferred terms of each type
  M.pmaxs = [0, 0];
  for (let i = 0; i <= 4000; i++) { const [p, q] = P(M.ylo + (M.yhi - M.ylo) * i / 4000); M.pmaxs[0] = Math.max(M.pmaxs[0], p); M.pmaxs[1] = Math.max(M.pmaxs[1], q); }
  M.pmax = 0.5 * (M.pmaxs[0] + M.pmaxs[1]);
  M.ok = !M.err;
  return M;
}
// the four trades of the universality tests; the host of the Letter is makeModel
function asymHost(Gp, Gm, rp, rm, D) {
  const mp = 0.5 + D / 2, mm = 0.5 - D / 2;
  return makeTrade({ type: 'asym', lp: x => [Gp * (rp - Math.abs(x - mp)), Gm * (rm - Math.abs(x - mm))], bracket: [mm, mp], sym: Gp === Gm && rp === rm, budget: true });
}
function probitHost(c, D, pc) {
  const r = D / 2 + PhiInv(pc) / c, mp = 0.5 + D / 2, mm = 0.5 - D / 2;
  return makeTrade({ type: 'probit', lp: x => [logitPhi(c * (r - Math.abs(x - mp))), logitPhi(c * (r - Math.abs(x - mm)))], bracket: [mm, mp], sym: true, budget: true });
}
function gaussHost(s, D, pc) {
  const d = D / 2, p0 = pc / Math.exp(-d * d / (2 * s * s)), mp = 0.5 + D / 2, mm = 0.5 - D / 2;
  if (!(p0 < 1)) return { type: 'gauss', ok: false, err: `acceptance at the preferred terms would exceed 1 (p₀ = ${p0.toFixed(3)})` };
  const lg = m => x => { const lnp = Math.log(p0) - (x - m) * (x - m) / (2 * s * s); return lnp - Math.log1p(-Math.exp(lnp)); };
  const fp = lg(mp), fm = lg(mm);
  const M = makeTrade({ type: 'gauss', lp: x => [fp(x), fm(x)], bracket: [mm, mp], sym: true, budget: true });
  M.p0 = p0; return M;
}
function allowanceSale(Gp, Gm, xc, pc) {
  const L = Math.log(pc / (1 - pc)), cp = xc + L / Gp, cm = xc + L / Gm;
  const M = makeTrade({ type: 'sale', lp: x => [Gp * (cp - x), Gm * (cm - x)], bracket: [0.001, 0.999], revenue: true, budget: false });
  M.cp = cp; M.cm = cm; return M;
}

// ---------------------------------------------------------------- buyers
// one-step objective of each buyer at belief l and terms y
function objective(M, kind, lam, l) {
  const w = sig(l);
  return y => {
    const [up, um] = M.u(y), pp = sig(up), pm = sig(um), pb = w * pp + (1 - w) * pm, R = M.R(w, y, pp, pm);
    if (kind === 'prag') return -R;
    if (kind === 'std') return -lam * R - (Hb(pb) - w * Hb(pp) - (1 - w) * Hb(pm));
    const i1 = M.info(l + M.inc(y, 1)), i0 = M.info(l + M.inc(y, 0));   // ergodic, Eq. (11)
    if (i1 <= 0 || i0 <= 0) return Infinity;
    return -lam * R - (pb * Math.log(i1) + (1 - pb) * Math.log(i0));
  };
}
function argmin(f, lo, hi) {   // global grid, then golden section inside the best cell
  const n = 1200, dx = (hi - lo) / n;
  let jb = 0, fb = Infinity;
  for (let j = 0; j <= n; j++) { const v = f(lo + j * dx); if (v < fb) { fb = v; jb = j; } }
  let a = lo + Math.max(0, jb - 1) * dx, b = lo + Math.min(n, jb + 1) * dx;
  const g = (Math.sqrt(5) - 1) / 2;
  let c = b - g * (b - a), d = a + g * (b - a), fc = f(c), fd = f(d);
  for (let k = 0; k < 60; k++) {
    if (fc < fd) { b = d; d = c; fd = fc; c = b - g * (b - a); fc = f(c); }
    else { a = c; c = d; fc = fd; d = a + g * (b - a); fd = f(d); }
  }
  const y = 0.5 * (a + b), yg = lo + jb * dx;
  return f(y) <= fb ? y : yg;
}
// policy tabulated on log-spaced deviations |l - lc| from the confounded belief, on both sides
// (mirrored for symmetric hosts); below the grid the exact linear response on the compromise branch
function makePolicy(M, kind, lam) {
  const n = 320, lmin = 1e-4, lmax = 40, L = Math.log(lmax / lmin), lc = M.lc;
  const yp = new Float64Array(n), ym = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const d = lmin * Math.exp(L * i / (n - 1));
    yp[i] = argmin(objective(M, kind, lam, lc + d), M.ylo, M.yhi);
    ym[i] = M.sym ? -yp[i] : argmin(objective(M, kind, lam, lc - d), M.ylo, M.yhi);
  }
  const g = M.g(kind, lam);
  const onBranch = kind !== 'erg' && Math.abs(yp[0]) < 0.05 && Math.abs(ym[0]) < 0.05 && isFinite(g);
  const pol = (l, rng) => {
    const dl = l - lc, a = Math.abs(dl);
    const pos = dl > 0 ? true : dl < 0 ? false : rng() < 0.5, ys = pos ? yp : ym;
    if (a < lmin) return onBranch ? g * dl : ys[0];   // exact linear response below the grid
    if (a >= lmax) return ys[n - 1];
    const t = Math.log(a / lmin) / L * (n - 1), k = Math.min(n - 2, Math.floor(t)), f = t - k;
    const y0 = ys[k], y1 = ys[k + 1];
    return Math.abs(y1 - y0) > 1e-3 ? (f < 0.5 ? y0 : y1) : y0 + f * (y1 - y0);
  };
  pol.kind = kind; pol.lam = lam; pol.onBranch = onBranch; pol.y0 = yp[0];
  return pol;
}

// runs: independent buyers; types drawn evenly; l0 ~ lc + N(0, s0) or lc +- l0 with random sign
function simulate(M, pol, o) {
  const rng = mulberry32(o.seed >>> 0), R = o.runs, N = o.N, a = M.alpha, lc = M.lc;
  const E = new Float64Array(R), learned = new Uint8Array(R);
  const info = o.info ? new Float64Array((N + 1) * R) : null;
  const cumI = o.info ? new Float64Array(N + 1) : null;
  const paths = [];
  for (let k = 0; k < R; k++) {
    const th = rng() < 0.5 ? 1 : -1;
    let l = lc + (o.l0 != null ? (rng() < 0.5 ? o.l0 : -o.l0) : o.s0 * gauss(rng));
    let e = 0, acc = M.info(l);
    const path = k < (o.paths || 0) ? new Float32Array(N + 1) : null;
    for (let t = 0; t < N; t++) {
      if (info) { info[t * R + k] = M.info(l); cumI[t] += acc; }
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
    if (info) { info[N * R + k] = M.info(l); cumI[N] += acc; }
    if (path) { path[N] = sig(th * l); paths.push(path); }
    E[k] = e; learned[k] = th * l > 5 ? 1 : 0;
  }
  if (cumI) for (let t = 0; t <= N; t++) cumI[t] /= R;
  return { E, learned, info, cumI, paths, R, N };
}
const survival = (sim, b) => { let c = 0; const B = b * sim.N + 1e-9; for (const e of sim.E) if (e <= B) c++; return c / sim.R; };
function survivalInformed(M, N, b) {     // k acceptances ~ Bin(N, pmax of the true type); survive if N - alpha k <= bN
  const kmin = Math.ceil((N - b * N - 1e-9) / M.alpha);
  let lf = [0]; for (let i = 1; i <= N; i++) lf[i] = lf[i - 1] + Math.log(i);
  let tot = 0;
  for (const p of M.pmaxs) {
    let s = 0;
    for (let k = Math.max(0, kmin); k <= N; k++) s += Math.exp(lf[N] - lf[k] - lf[N - k] + k * Math.log(p) + (N - k) * Math.log1p(-p));
    tot += Math.min(1, s) / M.pmaxs.length;
  }
  return tot;
}

// ---------------------------------------------------------------- recorded trades and the normal form
// One recorded trade of a single buyer: offers x_t and responses a_t of a host of type th.
function recordTrade(M, pol, o) {
  const rng = mulberry32(o.seed >>> 0), N = o.N, th = o.th ?? (rng() < 0.5 ? 1 : -1);
  let l = M.lc + (o.dl0 ?? 0.05) * (rng() < 0.5 ? 1 : -1);
  const x = new Float64Array(N + 1), a = new Float64Array(N);
  for (let t = 0; t <= N; t++) {
    const y = pol(l, rng); x[t] = M.xc + y + (o.noise ? o.noise * gauss(rng) : 0);
    if (t === N) break;
    const [up, um] = M.u(y), acc = rng() < sig(th > 0 ? up : um) ? 1 : 0;
    a[t] = acc; if (Math.abs(l) < 60) l += M.inc(y, acc);
  }
  return { x, a, th };
}
// Least-squares fit of the universal map, Eq. (6) of the Letter, written for the offers,
//   x_{t+1} - x_t = K (a_t - p_c)(x_t - x_c) + e_t ,
// to transitions (x_t, a_t, x_{t+1}) taken within each series. For a fixed x_c the model is
// linear in K and K p_c, so the residual sum of squares is profiled over x_c.
function mapAt(T, idx, c, s2) {
  // weighted least squares of dx = K a y - K p y with weights 1/(y^2 + s^2): relative errors for
  // deviations above the scale s of the noise, absolute errors below it
  // the variance of a step grows with the deviation, v_t = tau^2 (y_t^2 + s^2); tau^2 is profiled out,
  // so the objective is n ln(weighted RSS / n) + sum ln(y_t^2 + s^2)
  let S11 = 0, S12 = 0, S22 = 0, T1 = 0, T2 = 0, Wdd = 0, lv = 0, n = 0;
  for (const i of idx) {
    const y = T.x[i] - c, a = T.a[i], d = T.d[i], v = y * y + s2, w = 1 / v, ay = a * y;
    S11 += w * ay * ay; S12 += w * ay * y; S22 += w * y * y; T1 += w * ay * d; T2 += w * y * d; Wdd += w * d * d; lv += Math.log(v); n++;
  }
  const det = S11 * S22 - S12 * S12;
  let b1 = 0, b2 = 0;
  if (det > 1e-12 * S11 * S22) { b1 = (T1 * S22 - T2 * S12) / det; b2 = (S11 * T2 - S12 * T1) / det; }
  const wr = Math.max(1e-16 * Wdd, Wdd - b1 * T1 - b2 * T2);   // floor: rounding of the offers
  return { rss: n * Math.log(wr / n) + lv, K: b1, Kp: -b2 };
}
function profileXc(T, idx, lo, hi, s2, hint) {
  const n = 200, vals = new Float64Array(n + 1);
  for (let i = 0; i <= n; i++) vals[i] = mapAt(T, idx, lo + (hi - lo) * i / n, s2).rss;
  // golden-section refinement around the three lowest local minima of the grid
  const mins = [];
  for (let i = 0; i <= n; i++) if ((i === 0 || vals[i] <= vals[i - 1]) && (i === n || vals[i] <= vals[i + 1])) mins.push(i);
  mins.sort((u, w) => vals[u] - vals[w]);
  const gr = (Math.sqrt(5) - 1) / 2; let best = null;
  const starts = mins.slice(0, 3).map(bi => [lo + (hi - lo) * Math.max(0, bi - 1) / n, lo + (hi - lo) * Math.min(n, bi + 1) / n, bi === 0 || bi === n]);
  if (hint) starts.push([hint[0] - hint[1], hint[0] + hint[1], false]);   // a narrow window around a known estimate
  for (let [a, b, edge] of starts) {
    for (let k = 0; k < 60; k++) { const c1 = b - gr * (b - a), c2 = a + gr * (b - a); if (mapAt(T, idx, c1, s2).rss < mapAt(T, idx, c2, s2).rss) b = c2; else a = c1; }
    const c = 0.5 * (a + b), r = mapAt(T, idx, c, s2);
    if (!best || r.rss < best.rss) best = { xc: c, K: r.K, pc: r.K !== 0 ? r.Kp / r.K : NaN, rss: r.rss, edge };
  }
  if (hint) { const r = mapAt(T, idx, hint[0], s2); if (r.rss < best.rss) best = { xc: hint[0], K: r.K, pc: r.K !== 0 ? r.Kp / r.K : NaN, rss: r.rss, edge: false }; }
  return best;
}
// the noise scale s of the offers is profiled over a logarithmic grid unless it is given
function profileAll(T, idx, lo, hi, span, scale) {
  if (scale != null) { const s2 = scale * scale; return Object.assign(profileXc(T, idx, lo, hi, s2), { s2 }); }
  let best = null;
  for (let k = 0; k <= 12; k++) {
    const sc = span * Math.pow(10, -6 + 5.5 * k / 12), s2 = sc * sc, r = profileXc(T, idx, lo, hi, s2);
    if (!best || r.rss < best.rss) best = Object.assign(r, { s2 });
  }
  return best;
}
// series: array of { x: [...], a: [...] } with a_t in [0, 1]; a_t refers to the offer x_t.
function mapTransitions(series) {
  const X = [], A = [], D = [];
  for (const s of series) for (let t = 0; t + 1 < s.x.length && t < s.a.length; t++) {
    const x0 = +s.x[t], x1 = +s.x[t + 1], a = +s.a[t];
    if (isFinite(x0) && isFinite(x1) && isFinite(a)) { X.push(x0); A.push(a); D.push(x1 - x0); }
  }
  return { x: Float64Array.from(X), a: Float64Array.from(A), d: Float64Array.from(D), n: X.length };
}
function fitMap(series, o = {}) {
  const T = mapTransitions(series), n = T.n;
  if (n < 6) return { ok: false, err: 'at least six transitions are needed', n };
  let lo = Infinity, hi = -Infinity; for (const v of T.x) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  const span = Math.max(hi - lo, 1e-9 * Math.max(1, Math.abs(hi))), L = o.lo ?? lo - 3 * span, H = o.hi ?? hi + 3 * span;
  const all = Array.from({ length: n }, (_, i) => i);
  const f = profileAll(T, all, L, H, span, o.scale), s2 = f.s2, sc = Math.sqrt(s2);
  let abar = 0; for (const v of T.a) abar += v; abar /= n;
  const lam = (K, p) => (p > 0 && p < 1 && isFinite(K)) ? Lam(K, p) : NaN;
  const out = { ok: true, n, xc: f.xc, K: f.K, pc: f.pc, abar, rss: f.rss, edge: f.edge, lo: L, hi: H };
  out.U1 = 1 + f.K * (1 - f.pc); out.U0 = 1 - f.K * f.pc; out.Lam = lam(f.K, f.pc);
  out.nu = isFinite(out.Lam) && out.Lam < 0 && f.K > 0 ? nuOf(f.K, f.pc) : NaN;
  out.scale = sc;
  const rng = mulberry32((o.seed ?? 7) >>> 0), B = o.boot ?? 300, P = o.perm ?? 300, q = (arr, v) => { const s = arr.filter(isFinite).sort((u, w) => u - w); return s.length ? s[Math.min(s.length - 1, Math.max(0, Math.floor(v * s.length)))] : NaN; };
  // pairs bootstrap over transitions; resamples search x_c within one data span of the estimate
  const wl = Math.max(L, f.xc - span), wh = Math.min(H, f.xc + span), hint = [f.xc, 0.02 * span + 10 * Math.sqrt(s2)];
  const bK = [], bP = [], bL = [], bX = [];
  for (let b = 0; b < B; b++) {
    const idx = new Array(n); for (let i = 0; i < n; i++) idx[i] = Math.floor(rng() * n);
    const g = profileXc(T, idx, wl, wh, s2, hint); bK.push(g.K); bP.push(g.pc); bL.push(lam(g.K, g.pc)); bX.push(g.xc);
  }
  const lev = o.level ?? 0.9, a2 = (1 - lev) / 2;
  out.ci = { K: [q(bK, a2), q(bK, 1 - a2)], pc: [q(bP, a2), q(bP, 1 - a2)], Lam: [q(bL, a2), q(bL, 1 - a2)], xc: [q(bX, a2), q(bX, 1 - a2)] };
  out.pLamNeg = bL.filter(isFinite).length ? bL.filter(v => v < 0).length / bL.filter(isFinite).length : NaN;
  // permutation test: does the response steer the next offer? Shuffle a_t, keep offers and steps.
  let ge = 0; const Ap = Float64Array.from(T.a);
  for (let k = 0; k < P; k++) {
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)), tmp = Ap[i]; Ap[i] = Ap[j]; Ap[j] = tmp; }
    const g = profileXc({ x: T.x, a: Ap, d: T.d }, all, L, H, s2); if (g.rss <= f.rss) ge++;
  }
  out.pPerm = (ge + 1) / (P + 1);
  out.phase = !(out.pPerm < 0.05) ? 'none' : !isFinite(out.Lam) ? 'undef' : out.Lam < 0 ? 'attractor' : 'learning';
  out.T = T;
  return out;
}
if (typeof module !== 'undefined') module.exports = { recordTrade, fitMap, mapTransitions, sig, infoL, infoRel, Phi, PhiInv, logitPhi, makeModel, makeTrade, asymHost, probitHost, gaussHost, allowanceSale, Kof, Lam, Ka, nuOf, objective, makePolicy, simulate, survival, survivalInformed, mulberry32 };
