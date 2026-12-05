"""Figures of the Letter, drawn for Physical Review Letters.

All four figures are one column wide (8.6 cm). Text is set by LaTeX in Computer Modern at 9.5 pt,
the typeface of the Letter, so that numerals are at least 2 mm and scripts at least 1.5 mm high in
print. Lines are at least 0.5 pt. Simulations are drawn as symbols, theory as lines.

One colour is bound to each kind of buyer in every figure:
    standard active-inference buyers   blues, darker for larger preference precision lambda
    ergodic buyer                      vermilion, squares
    pragmatic buyer                    grey, filled diamonds
    Bayes-optimal buyer                black, dashed
    informed buyer                     grey, dotted
Signed quantities use a diverging map centred on zero; densities and costs use a single-hue map.

Fig. 1(a) is a TikZ drawing (figures_src/fig1a.tex). This script draws Fig. 1(b,c) and joins both
into figures/fig1.pdf with pdflatex (figures_src/fig1.tex). LaTeX with the cm-super fonts is needed.

usage: python make_figures.py [outdir] [1 2 3 4]
"""
import numpy as np, sys, os, json, subprocess, shutil, hashlib, string
import matplotlib
matplotlib.use('Agg')
from matplotlib.backends.backend_pdf import PdfFile


def _subset_prefix(charset):
    """Name prefix of a font subset from its characters. Matplotlib derives it from the identity of
    a dict view for the Type 1 fonts of LaTeX text, which changes from run to run; a digest of the
    characters keeps reruns byte-identical."""
    h = int(hashlib.sha1(repr(sorted(charset)).encode()).hexdigest(), 16)
    return ''.join(string.ascii_uppercase[(h >> (5 * i)) % 26] for i in range(6)) + '+'


PdfFile._get_subset_prefix = staticmethod(_subset_prefix)
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LogNorm, PowerNorm, TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.optimize import brentq
from core import Params, Hb, thresholds, lyapunov

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'figures')
SRC = os.path.join(HERE, 'figures_src')
D = os.path.join(HERE, 'data')
W = 3.386                                    # one PRL column, 8.6 cm
FS = 9.5
plt.rcParams.update({
    'text.usetex': True, 'font.family': 'serif', 'font.serif': ['Computer Modern Roman'],
    'text.latex.preamble': r'\usepackage{amsmath}\usepackage{amssymb}',
    'font.size': FS, 'axes.labelsize': FS, 'axes.titlesize': FS, 'xtick.labelsize': FS,
    'ytick.labelsize': FS, 'legend.fontsize': FS,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.minor.width': 0.5, 'ytick.minor.width': 0.5, 'xtick.major.size': 3.2, 'ytick.major.size': 3.2,
    'xtick.minor.size': 1.8, 'ytick.minor.size': 1.8, 'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True, 'xtick.major.pad': 3.0, 'ytick.major.pad': 2.5,
    'axes.labelpad': 2.0, 'lines.linewidth': 1.1, 'lines.markersize': 3.8, 'lines.markeredgewidth': 0.8,
    'legend.frameon': False, 'legend.handlelength': 1.8, 'legend.handletextpad': 0.4,
    'legend.labelspacing': 0.2, 'legend.borderaxespad': 0.2, 'legend.columnspacing': 1.0,
    'legend.borderpad': 0.1, 'savefig.dpi': 600, 'pdf.compression': 9,
})
# colours (no green; distinguishable in greyscale by symbol and dash)
BLACK, GREY, LGREY = '#000000', '#5f5f5f', '#9a9a9a'
STD = {1.4: '#6baed6', 3: '#2b7bba', 20: '#08306b'}     # standard buyers, light to dark with lambda
STDC = '#2b7bba'                                       # standard buyer when lambda varies along the axis
ERG = '#d55e00'                                        # ergodic buyer
PRAG = '#5f5f5f'                                       # pragmatic buyer
WIN = '#ececec'                                        # budget window
BAND1, BAND2 = '#dbe9f6', '#b3d1ec'                    # quantile ranges of the standard buyer
cm_blues = plt.get_cmap('Blues')

P = Params()
TH = thresholds(P)
PC = P.sigma_mid
LAM_A = brentq(lambda l: lyapunov(l, PC)[0], 2, 1e4)
PDF_META = {'CreationDate': None}     # no time stamp, so that reruns give byte-identical PDFs


def label(ax, s, x=0.04, y=0.95, ha='left', va='top', **kw):
    """Panel label (a), (b), ... inside the panel, as in PRL."""
    ax.text(x, y, s, transform=ax.transAxes, ha=ha, va=va, zorder=30, **kw)


def axes_in(fig, l, b, w, h):
    """Axes placed in inches from the lower-left corner of the figure."""
    fw, fh = fig.get_size_inches()
    return fig.add_axes([l / fw, b / fh, w / fw, h / fh])


def logticks(ax, axis='x'):
    loc = mticker.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=20)
    (ax.xaxis if axis == 'x' else ax.yaxis).set_minor_locator(loc)
    (ax.xaxis if axis == 'x' else ax.yaxis).set_minor_formatter(mticker.NullFormatter())


# --------------------------------------------------------------------------- Fig. 1
def fig1():
    """Fig. 1(b,c) from the model functions; joined with the TikZ panel (a)."""
    H = 1.55
    fig = plt.figure(figsize=(W, H))
    y0, h = 0.36, 1.12
    axB1 = axes_in(fig, 0.42, y0 + 0.45, 1.18, h - 0.45)
    axB2 = axes_in(fig, 0.42, y0, 1.18, 0.40)
    axC = axes_in(fig, 1.98, y0, 0.86, h)
    cax = axes_in(fig, 2.89, y0, 0.065, h)
    x = np.linspace(0, 1, 2001)
    pp, pm = P.pH(x), P.pL(x)            # p_+ peaks at m_+ = 0.7, p_- at m_- = 0.3
    pb = 0.5 * (pp + pm)
    I = Hb(pb) - 0.5 * Hb(pp) - 0.5 * Hb(pm)
    # (b) top: acceptance probabilities and their mean under ignorance
    for ax in (axB1, axB2):
        for m in (P.mL, P.mH):
            ax.axvline(m, color='#cfcfcf', lw=0.5, zorder=0)
    axB1.plot(x, pp, color=STD[20], lw=1.2)
    axB1.plot(x, pm, color='#a63603', lw=1.2, ls=(0, (4, 1.6)))
    axB1.plot(x, pb, color=GREY, lw=1.0, ls=':')
    axB1.plot([0.5], [PC], marker='D', ms=4.2, color=BLACK, mew=0, zorder=5)
    axB1.text(P.mL, 1.07, r'$p_-$', color='#a63603', ha='center', va='bottom')
    axB1.text(P.mH, 1.07, r'$p_+$', color=STD[20], ha='center', va='bottom')
    axB1.set_ylim(0, 1.42); axB1.set_yticks([0, 0.5, 1]); axB1.set_yticklabels(['0', '0.5', '1'])
    axB1.set_xlim(0, 1); axB1.tick_params(labelbottom=False)
    axB1.set_ylabel('acceptance', labelpad=2)
    # (b) bottom: information gain and forgone acceptance under ignorance
    axB2.fill_between(x, 0, I, color=BAND1, lw=0, zorder=0)
    axB2.plot(x, I, color=STD[20], lw=1.1)
    axB2.plot(x, PC - pb, color=BLACK, lw=0.9, ls='-.')
    axB2.text(0.5, 0.40, r'$I_{1/2}$', color=STD[20], ha='center', va='bottom')
    axB2.set_ylim(0, 0.82); axB2.set_yticks([0, 0.5]); axB2.set_yticklabels(['0', '0.5'])
    axB2.set_xlim(0, 1)
    axB2.set_xticks([0, P.mL, 0.5, P.mH, 1]); axB2.set_xticklabels(['0', r'$m_-$', '', r'$m_+$', '1'])
    axB2.set_xlabel(r'terms $x$', labelpad=1)
    label(axB1, '(b)', x=0.03, y=0.96)
    # (c) expected free energy under ignorance relative to its minimum
    lam = np.logspace(np.log10(0.27), np.log10(11.5), 300)
    xx = np.linspace(0, 1, 801)
    pp2, pm2 = P.pH(xx), P.pL(xx)
    pb2 = 0.5 * (pp2 + pm2)
    I2 = Hb(pb2) - 0.5 * Hb(pp2) - 0.5 * Hb(pm2)
    G = -lam[:, None] * pb2[None, :] - I2[None, :]
    Grel = G - G.min(axis=1, keepdims=True)
    im = axC.pcolormesh(xx, lam, Grel, cmap=cm_blues, norm=PowerNorm(0.5, vmin=0, vmax=1.5),
                        shading='auto', rasterized=True)
    for l in np.logspace(np.log10(0.3), np.log10(10), 13):
        g = -l * pb2 - I2
        j = np.argmin(g)
        xs = [xx[j], 1 - xx[j]] if abs(xx[j] - 0.5) > 1e-3 else [0.5]
        axC.plot(xs, [l] * len(xs), 'o', ms=3.6, mfc='white', mec=BLACK, mew=0.7, zorder=4)
    axC.axhline(TH['rho_max'], color=BLACK, ls='-', lw=0.8)
    axC.axhline(TH['lam_loc'], color=BLACK, ls='--', lw=0.8)
    axC.text(0.60, TH['rho_max'] * 1.06, r'$\lambda_{\rm c}$', ha='left', va='bottom')
    axC.text(0.60, TH['lam_loc'] / 1.06, r'$\lambda_{\rm s}$', ha='left', va='top')
    axC.set_yscale('log'); axC.set_ylim(0.27, 11.5); axC.set_xlim(0, 1)
    axC.set_yticks([1, 10]); axC.set_yticklabels(['1', '10']); logticks(axC, 'y')
    axC.set_xlabel(r'terms $x$', labelpad=1); axC.set_ylabel(r'precision $\lambda$', labelpad=1)
    axC.set_xticks([0, 0.5, 1]); axC.set_xticklabels(['0', '0.5', '1'])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.5, 1, 1.5])
    cb.ax.set_yticklabels(['0', '0.5', '1', '1.5']); cb.ax.tick_params(width=0.6, length=2.2, direction='out')
    cb.outline.set_linewidth(0.6)
    cb.set_label(r'$G_{1/2}-\min_x G_{1/2}$', labelpad=3)
    label(axC, '(c)', x=0.05, y=0.95, color='white')
    fig.savefig(os.path.join(SRC, 'fig1bc.pdf'), metadata=PDF_META)
    plt.close(fig)
    # join with the TikZ panel (a)
    for f in ('fig1a', 'fig1'):
        subprocess.run(['pdflatex', '-interaction=nonstopmode', f + '.tex'], cwd=SRC, check=True,
                       stdout=subprocess.DEVNULL)
    shutil.copy(os.path.join(SRC, 'fig1.pdf'), os.path.join(OUT, 'fig1.pdf'))


# --------------------------------------------------------------------------- Fig. 2
def fig2():
    from universal import Lam, nu_of, K_a
    fan = np.load(os.path.join(D, 'ergodic_fan.npz'))
    H = 2.81
    fig = plt.figure(figsize=(W, H))
    axF = axes_in(fig, 0.56, 1.79, 2.68, 0.98)
    axA = axes_in(fig, 0.56, 0.37, 2.16, 1.03)
    caxA = axes_in(fig, 2.79, 0.37, 0.065, 1.03)
    # (a) information of standard buyers (lambda = 20) and of ergodic buyers
    t = np.arange(int(fan['T']) + 1); q = fan['aif_q'].copy()
    # quantiles of the discrete response sequence oscillate from round to round; show their running
    # geometric mean over eleven rounds (the first five rounds keep the raw values)
    lq = np.log(np.maximum(q, 1e-300)); sm = lq.copy()
    for k in range(5, len(t)):
        sm[k] = lq[k - 5:min(len(t), k + 6)].mean(axis=0)
    q = np.exp(sm); floor = 1e-16
    axF.fill_between(t, np.maximum(q[:, 0], floor), q[:, 4], color=BAND1, lw=0, zorder=0)
    axF.fill_between(t, np.maximum(q[:, 1], floor), q[:, 3], color=BAND2, lw=0, zorder=1)
    axF.plot(t, fan['aif_mean'], color='#b9b9b9', lw=2.6, solid_capstyle='butt', zorder=4)
    axF.plot(t, fan['aif_cumI'], color=BLACK, lw=0.9, ls=(0, (3.2, 1.8)), zorder=5)
    axF.plot(t, q[:, 2], color=STD[20], lw=1.1, marker='o', markevery=(0, 15), mfc='white', zorder=6)
    axF.plot(t, fan['erg_q'][:, 2], color=ERG, lw=1.1, marker='s', markevery=(5, 15), mfc='white', zorder=6)
    Kf = float(lyapunov(20.0, PC)[2]); I0 = float(q[0, 2])
    rate_ens = np.log(1 + Kf ** 2 * PC * (1 - PC)); shift = 40.0   # ensemble guide drawn above the mean
    te = np.linspace(2, 42, 40); tt = np.linspace(0, 150, 60)
    axF.plot(te, shift * I0 * np.exp(rate_ens * te), color=BLACK, lw=0.8, ls=':', zorder=3)
    axF.plot(tt, I0 * np.exp(2 * Lam(Kf, PC) * tt) / 8, color=BLACK, lw=0.8, ls=':', zorder=3)
    axF.set_yscale('log'); axF.set_xlim(0, 150); axF.set_ylim(3e-18, 2e3)
    axF.set_yticks([1e-12, 1e-8, 1e-4, 1]); axF.set_yticklabels([r'$10^{-12}$', r'$10^{-8}$', r'$10^{-4}$', r'$1$'])
    axF.yaxis.set_minor_locator(mticker.NullLocator())
    axF.set_xticks([0, 50, 100, 150])
    axF.set_xlabel(r'round $t$', labelpad=1); axF.set_ylabel(r'information $\mathcal{I}_t$', labelpad=2)
    axF.text(147, 2.0, 'ergodic, median', color=ERG, ha='right', va='bottom')
    axF.text(147, 2.0e-3, r'mean $=\mathcal{I}_0+\sum I_{w}$', ha='right', va='top')
    axF.text(147, 1.2e-14, 'standard, median', color=STD[20], ha='right', va='top')
    # slope labels along the two guides
    for (t0, t1, f, txt, dy) in [(4, 30, lambda s: shift * I0 * np.exp(rate_ens * s), 'ensemble rate', 1.8),
                                 (70, 110, lambda s: I0 * np.exp(2 * Lam(Kf, PC) * s) / 8, r'$2\Lambda$', 0.12)]:
        p0, p1 = axF.transData.transform([(t0, f(t0)), (t1, f(t1))])
        ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
        axF.text(t0, f(t0) * dy, txt, rotation=ang, rotation_mode='anchor', ha='left', va='bottom' if dy > 1 else 'top')
    label(axF, '(a)', x=0.025, y=0.06, va='bottom')
    # (b) universal phase diagram: Lyapunov exponent (colour) and learning exponent (contours)
    Klo, Khi = 0.40, 8.0
    pg = np.linspace(0.52, 0.99, 300); Kg = np.geomspace(Klo, Khi, 300)
    PP, KK = np.meshgrid(pg, Kg)
    with np.errstate(divide='ignore'):
        LL = np.clip(Lam(KK, PP), -0.6, 2.0)
    imA = axA.pcolormesh(PP, KK, LL, cmap='RdBu_r', norm=TwoSlopeNorm(vmin=-0.3, vcenter=0.0, vmax=0.9),
                         shading='auto', rasterized=True)
    pn = np.linspace(0.53, 0.985, 90); Kn = np.geomspace(1.0, 3.2, 160)
    NU = np.full((len(Kn), len(pn)), np.nan)
    for j, p in enumerate(pn):
        ka = K_a(p)
        for i, k in enumerate(Kn):
            if 1 / p < k < ka:
                NU[i, j] = nu_of(k, p)
    cs = axA.contour(pn, Kn, NU, levels=[0.25, 0.5, 0.75], colors=BLACK, linewidths=0.45, linestyles=':')
    axA.plot(pg, [K_a(p) for p in pg], color=BLACK, lw=1.1)
    axA.plot(pg, 1 / pg, color=BLACK, ls='--', lw=0.9)
    axA.plot(pg, 1 / (2 * pg - 1), color=BLACK, ls='-.', lw=0.9)
    pa = brentq(lambda p: K_a(p) - 1 / (2 * p - 1), 0.6, 0.95)
    axA.plot([pa], [K_a(pa)], 'o', ms=4.2, color='white', mec=BLACK, mew=0.8, zorder=5)
    arr = dict(arrowstyle='-|>', lw=0.9, mutation_scale=7, shrinkA=0, shrinkB=0, color=BLACK)
    # paths of the Curie-Weiss law for falling temperature: logit host from K(lambda_c) to K_inf = lambda_s,
    # allowance sale from the onset of the compromise (lambda = 3.88, Sec. S6) to its K_inf
    from universal import allowance_sale
    Ms = allowance_sale(100, 20, 0.3, 0.9); xs_, pcs_, Ds_ = Ms.confounding(0.3)
    Kinf_s, lams_s = Ms.theory(xs_, pcs_, Ds_, Ms.ell_star(xs_))
    K_top = float(lyapunov(TH['rho_max'], PC)[2])
    axA.annotate('', xy=(0.9, 1 / (2 * PC - 1)), xytext=(0.9, min(K_top, 7.6)), arrowprops=arr)
    axA.annotate('', xy=(0.9, Kinf_s), xytext=(0.9, Kinf_s * 3.88 / (3.88 - lams_s)), arrowprops=arr)
    axA.set_yscale('log'); axA.set_xlim(0.52, 0.99); axA.set_ylim(Klo, Khi)
    axA.set_yticks([0.5, 1, 2, 5]); axA.set_yticklabels(['0.5', '1', '2', '5']); logticks(axA, 'y')
    axA.set_xticks([0.6, 0.7, 0.8, 0.9])
    axA.set_xlabel(r'acceptance probability $p_{\rm c}$', labelpad=1)
    axA.set_ylabel(r'loop gain $K$', labelpad=2)
    axA.text(0.785, 3.6, r'learning, $\Lambda>0$', ha='center', va='center')
    axA.text(0.74, 0.60, r'attractor, $\nu=1$', ha='center', va='center')
    axA.text(0.538, 2.75, r'$K_{\rm a}$', ha='left', va='bottom')
    axA.text(0.538, 1.70, r'$1/p_{\rm c}$', ha='left', va='top', color='white')
    axA.text(0.592, 6.4, r'$K_\infty$', ha='left', va='center')
    axA.text(pa + 0.012, K_a(pa) * 1.12, r'$p_{\rm a}$', ha='left', va='bottom')
    cbA = fig.colorbar(imA, cax=caxA, ticks=[-0.3, 0, 0.3, 0.6, 0.9])
    cbA.ax.set_yticklabels([r'$-0.3$', '0', '0.3', '0.6', '0.9'])
    cbA.ax.tick_params(width=0.6, length=2.2, direction='out'); cbA.outline.set_linewidth(0.6)
    cbA.set_label(r'Lyapunov exponent $\Lambda$', labelpad=3)
    label(axA, '(b)', x=0.025, y=0.06, va='bottom')
    fig.savefig(os.path.join(OUT, 'fig2.pdf'), metadata=PDF_META)
    plt.close(fig)
    return cs


# --------------------------------------------------------------------------- Fig. 3
def fig3():
    from universal import Lam, nu_of
    ul = json.load(open(os.path.join(D, 'universal_lam.json')))
    un = json.load(open(os.path.join(D, 'universal_nu.json')))
    H = 1.92
    fig = plt.figure(figsize=(W, H))
    axB = axes_in(fig, 0.44, 0.37, 1.22, 1.07)
    axC = axes_in(fig, 2.08, 0.37, 1.22, 1.07)
    LOGIT, PROBIT, GAUSS, SALE = '#2b7bba', '#6a51a3', '#b8860b', '#7f3b08'
    mk = {'logit20': ('o', LOGIT), 'logit8': ('s', LOGIT), 'logit60': ('p', LOGIT), 'probit': ('^', PROBIT),
          'gauss': ('v', GAUSS), 'seller': ('D', SALE)}
    names = {'logit20': r'logit, $\Gamma=20$', 'logit8': r'logit, $\Gamma=8$', 'logit60': r'logit, $\Gamma=60$',
             'probit': 'probit', 'gauss': 'Gaussian', 'seller': 'allowance sale'}
    # (a) Lyapunov exponents
    Kg = np.geomspace(0.3, 12, 900)
    axB.axhspan(-0.3, 0, color='#eef3fa', lw=0, zorder=0)
    axB.axhline(0, color=LGREY, lw=0.5, zorder=0)
    for p, lsty in [(0.8, ':'), (0.9, '-'), (0.95, '--')]:
        axB.plot(Kg, Lam(Kg, p), color=BLACK, ls=lsty, lw=0.9, zorder=1)
    for r in ul:
        key = r['model'].split('_')[0]
        key = 'probit' if key.startswith('probit') else 'gauss' if key.startswith('gauss') else 'seller' if key.startswith('seller') else key
        m, c = mk[key]
        fs = {0.8: 'left', 0.9: 'none', 0.95: 'full'}[round(r['pc'], 2)]     # half 0.80, open 0.90, filled 0.95
        axB.plot(r['K'], r['Lam_sim'], m, color=c, fillstyle=fs if fs != 'none' else 'full',
                 mfc=c if fs != 'none' else 'white', mfcalt='white', zorder=3)
    axB.set_xscale('log'); axB.set_xlim(0.42, 12); axB.set_ylim(-0.3, 1.0)
    axB.set_xticks([0.5, 1, 2, 5, 10]); axB.set_xticklabels(['0.5', '1', '2', '5', '10']); logticks(axB, 'x')
    axB.set_yticks([0, 0.5, 1]); axB.set_yticklabels(['0', '0.5', '1'])
    axB.set_xlabel(r'loop gain $K$', labelpad=1); axB.set_ylabel(r'Lyapunov exponent $\Lambda$', labelpad=2)
    label(axB, '(a)')
    # (b) learning exponents
    sty2 = {'logit20': 'logit20', 'logit8': 'logit8', 'logit60': 'logit60', 'logit95': 'logit20',
            'probit95': 'probit', 'seller2': 'seller'}
    Kc = np.linspace(0.4, 1.6, 700)
    for p, lsty in [(0.9, '-'), (0.95, '--')]:
        axC.plot(Kc, [nu_of(k, p) for k in Kc], color=BLACK, ls=lsty, lw=0.9, zorder=1)
    for r in un:
        m, c = mk[sty2[r['model']]]
        filled = r['pc'] > 0.92
        axC.errorbar(r['K'], r['nu_sim'], yerr=r['se'], fmt=m, color=c, mfc=c if filled else 'white',
                     elinewidth=0.6, capsize=0, zorder=3)
    axC.set_xlim(0.42, 1.6); axC.set_ylim(0, 1.18)
    axC.set_xticks([0.5, 1.0, 1.5]); axC.set_xticklabels(['0.5', '1.0', '1.5'])
    axC.set_yticks([0, 0.5, 1]); axC.set_yticklabels(['0', '0.5', '1'])
    axC.xaxis.set_minor_locator(mticker.MultipleLocator(0.1))
    axC.set_xlabel(r'loop gain $K$', labelpad=1); axC.set_ylabel(r'learning exponent $\nu$', labelpad=2)
    label(axC, '(b)', x=0.05, y=0.05, va='bottom')
    hs = [Line2D([], [], ls='none', marker=mk[k][0], color=mk[k][1], mfc='white') for k in names]
    fig.legend(hs, list(names.values()), loc='upper center', bbox_to_anchor=(0.53, 1.0), ncol=3,
               handlelength=1.0, columnspacing=1.0, handletextpad=0.3)
    fig.savefig(os.path.join(OUT, 'fig3.pdf'), metadata=PDF_META)
    plt.close(fig)


# --------------------------------------------------------------------------- Fig. 4
def fig4():
    s = np.load(os.path.join(D, 'surv_curves.npz'))
    es = np.load(os.path.join(D, 'ergodic_surv_b.npz'))
    el = np.load(os.path.join(D, 'ergodic_surv_lam.npz'))
    cal = np.load(os.path.join(D, 'calib_depth.npz'))
    ce = np.load(os.path.join(D, 'calib_ergodic.npz'))
    sn = np.load(os.path.join(D, 'surv_N.npz'))
    sl = np.load(os.path.join(D, 'sale.npz'))
    lo, hi = 1 - P.alpha * P.p_max, 1 - P.alpha * PC
    H = 3.06
    fig = plt.figure(figsize=(W, H))
    axA = axes_in(fig, 0.44, 1.67, 1.22, 0.88)
    axB = axes_in(fig, 2.08, 1.67, 1.22, 0.88)
    axK = axes_in(fig, 0.44, 0.37, 1.22, 0.88)
    axC = axes_in(fig, 2.08, 0.37, 0.80, 0.88)
    caxD = axes_in(fig, 2.93, 0.37, 0.065, 0.88)
    sty = [('aif1.4', STD[1.4], 'o', '-', r'$\lambda=1.4$'), ('aif3', STD[3], 'v', '-', r'$\lambda=3$'),
           ('aif20', STD[20], '^', '-', r'$\lambda=20$'), ('prag', PRAG, 'D', '-', 'pragmatic')]
    kw = dict(ms=3.6, lw=1.0)
    # (a) survival versus allowance, N = 200
    bb = s['bb']
    axA.axvspan(lo, hi, color=WIN, lw=0, zorder=0)
    axA.plot(bb, s['oracle'], color=LGREY, ls=':', lw=1.2, zorder=2)
    axA.plot(bb, s['bo'], color=BLACK, ls=(0, (3.5, 1.8)), lw=1.0, zorder=7)
    for key, c, m, ls, lab in sty:
        axA.plot(bb, s[key], color=c, ls=ls, marker=m, markevery=3, mfc=c if m == 'D' else 'white', zorder=4, **kw)
    axA.plot(es['bb'], es['erg20'], color=ERG, marker='s', markevery=(1, 3), mfc='white', zorder=6, **kw)
    for key, c in [('learn_aif20', STD[20]), ('learn_prag', PRAG)]:
        axA.plot([lo, hi], [float(sn[key][0])] * 2, color=c, ls=(0, (1, 1.3)), lw=1.0, zorder=3)
    axA.set_xlim(0.4975, 0.57); axA.set_ylim(-0.04, 1.08)
    axA.set_xticks([0.50, 0.52, 0.54, 0.56]); axA.set_xticklabels(['0.50', '0.52', '0.54', '0.56'])
    axA.set_yticks([0, 0.5, 1]); axA.set_yticklabels(['0', '0.5', '1'])
    axA.set_xlabel(r'allowance $b$', labelpad=1); axA.set_ylabel('survival probability', labelpad=2)
    axA.text(0.5245, 0.56, 'window', ha='center', va='center', color=GREY)
    label(axA, '(a)', x=0.96, y=0.08, ha='right', va='bottom')
    # (b) survival versus preference precision inside the window
    lams = el['lams']; xr = (lams[0] * 0.8, lams[-1] * 1.25)
    axB.axvspan(TH['rho_max'], LAM_A, color='#f3f3f3', lw=0, zorder=0)
    axB.axvspan(LAM_A, xr[1], color='#e2e2e2', lw=0, zorder=0)
    ib = int(np.argmin(np.abs(sn['Ns'] - 200)))
    axB.axhline(float(sn['bo'][ib]), color=BLACK, ls=(0, (3.5, 1.8)), lw=1.0, zorder=2)
    axB.axhline(float(el['prag']), color=PRAG, ls='-', lw=1.0, zorder=2)
    axB.plot(lams, el['aif'], color=STDC, marker='o', mfc='white', zorder=4, **kw)
    axB.plot(lams, el['erg'], color=ERG, marker='s', mfc='white', zorder=5, **kw)
    axB.set_xscale('log'); axB.set_xlim(*xr); axB.set_ylim(-0.04, 1.08)
    axB.set_xticks([1, 10, 100, 1000]); axB.set_xticklabels(['1', '10', r'$10^2$', r'$10^3$']); logticks(axB, 'x')
    axB.set_yticks([0, 0.5, 1]); axB.set_yticklabels(['0', '0.5', '1'])
    axB.set_xlabel(r'precision $\lambda$', labelpad=1)
    axB.axvline(TH['rho_max'], color=GREY, lw=0.5, zorder=1)
    axB.axvline(LAM_A, color=GREY, lw=0.5, ls='-.', zorder=1)
    axB.text(TH['rho_max'] * 1.12, 0.30, r'$\lambda_{\rm c}$', ha='left', va='center')
    axB.text(LAM_A * 1.12, 0.66, r'$\lambda_{\rm a}$', ha='left', va='center')
    label(axB, '(b)', x=0.96, y=0.24, ha='right', va='bottom')
    # (c) calibration with climate data and design-dependent depth, N = 24 years
    Tg = cal['T']; m = (Tg >= 1.60) & (Tg <= 1.80)
    axK.axvspan(float(cal['T_lo']), float(cal['T_hi']), color=WIN, lw=0, zorder=0)
    axK.plot(Tg[m], cal['oracle'][m], color=LGREY, ls=':', lw=1.2, drawstyle='steps-mid', zorder=2)
    axK.plot(Tg[m], cal['bo'][m], color=BLACK, ls=(0, (3.5, 1.8)), lw=1.0, drawstyle='steps-mid', zorder=7)
    for key, c, mk_, ls in [('aif1.4', STD[1.4], 'o', '-'), ('aif20', STD[20], '^', '-'), ('prag', PRAG, 'D', '-')]:
        axK.plot(Tg[m], cal[key][m], color=c, ls=ls, marker=mk_, markevery=4, mfc=c if mk_ == 'D' else 'white',
                 drawstyle='steps-mid', zorder=4, **kw)
    axK.plot(Tg[m], ce['erg20'][m], color=ERG, marker='s', markevery=(2, 4), mfc='white',
             drawstyle='steps-mid', zorder=6, **kw)
    axK.axvline(1.7, color=GREY, ls='-', lw=0.6, zorder=1)
    axK.text(1.709, 0.70, r'$1.7\,^\circ$C', ha='left', va='center', color=GREY)
    axK.set_xlim(1.60, 1.80); axK.set_ylim(-0.04, 1.08); axK.set_xticks([1.6, 1.7, 1.8])
    axK.set_xticklabels(['1.6', '1.7', '1.8']); axK.xaxis.set_minor_locator(mticker.MultipleLocator(0.02))
    axK.set_yticks([0, 0.5, 1]); axK.set_yticklabels(['0', '0.5', '1'])
    axK.set_xlabel(r'warming level $\Delta T$ ($^\circ$C)', labelpad=1); axK.set_ylabel('survival probability', labelpad=2)
    label(axK, '(c)', x=0.96, y=0.24, ha='right', va='bottom')
    # (d) posted prices of the allowance sale
    Hs = np.where(sl['H'] > 0, sl['H'], np.nan); bins = sl['bins']; Ts = int(sl['T'])
    imD = axC.pcolormesh(np.arange(Ts + 1) - 0.5, bins, Hs.T, cmap=cm_blues, norm=LogNorm(vmin=1e-4, vmax=1),
                         shading='flat', rasterized=True)
    axC.axhline(float(sl['xc']), color=BLACK, ls='--', lw=0.8)
    axC.axhline(float(sl['xp']), color=BLACK, ls=':', lw=0.8)
    axC.axhline(float(sl['xm']), color=BLACK, ls=':', lw=0.8)
    axC.set_xlim(0, Ts); axC.set_ylim(0.284, 0.331)
    axC.set_xticks([0, 200, 400]); axC.set_yticks([0.29, 0.30, 0.31, 0.32])
    axC.set_yticklabels(['0.29', '0.30', '0.31', '0.32'])
    axC.set_xlabel(r'round $t$', labelpad=1); axC.set_ylabel(r'posted price $x_t$', labelpad=2)
    cbD = fig.colorbar(imD, cax=caxD, ticks=[1e-4, 1e-2, 1])
    cbD.ax.set_yticklabels([r'$10^{-4}$', r'$10^{-2}$', r'$1$'])
    cbD.ax.tick_params(width=0.6, length=2.2, direction='out'); cbD.ax.minorticks_off(); cbD.outline.set_linewidth(0.6)
    label(axC, '(d)', x=0.94, y=0.60, ha='right', va='center')
    hs = [Line2D([], [], color=LGREY, ls=':', lw=1.2), Line2D([], [], color=BLACK, ls=(0, (3.5, 1.8)), lw=1.0)]
    hs += [Line2D([], [], color=c, ls=ls, marker=mk_, mfc=c if mk_ == 'D' else 'white', **kw) for _, c, mk_, ls, _ in sty]
    hs += [Line2D([], [], color=ERG, marker='s', mfc='white', **kw)]
    labs = ['informed', 'Bayes-optimal'] + [x[4] for x in sty] + ['ergodic']
    order = [0, 1, 5, 2, 3, 4, 6]          # columns: reference buyers, standard buyers, ergodic buyer
    fig.legend([hs[i] for i in order], [labs[i] for i in order],
               loc='upper center', bbox_to_anchor=(0.53, 1.0), ncol=3, handlelength=2.0,
               columnspacing=1.6, handletextpad=0.4)
    fig.savefig(os.path.join(OUT, 'fig4.pdf'), metadata=PDF_META)
    plt.close(fig)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    which = sys.argv[2:] if len(sys.argv) > 2 else ['1', '2', '3', '4']
    for k in which:
        {'1': fig1, '2': fig2, '3': fig3, '4': fig4}[k]()
