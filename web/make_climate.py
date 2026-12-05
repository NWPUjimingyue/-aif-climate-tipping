"""Writes web/src/climate.json, the climate calibration shown by the explorer, from the stored
data/calib_depth.npz and data/calib_ergodic.npz (Fig. 4(c) and Table S6 of the Letter's material).

The explorer lists the tipping elements whose avoidance probability differs by at least 0.01 between
the informed and the pragmatic buyer; the others are avoided alike by every buyer."""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent / 'data'


def r3(a):
    return [round(float(v), 3) for v in np.atleast_1d(a)]


def main():
    cd = np.load(DATA / 'calib_depth.npz')
    ce = np.load(DATA / 'calib_ergodic.npz')
    assert list(cd['tip_names']) == list(ce['tip_names'])
    out = {'T': r3(cd['T']), 'T_lo': round(float(cd['T_lo']), 3), 'T_hi': round(float(cd['T_hi']), 3)}
    for key, arr in [('oracle', cd['oracle']), ('bo', cd['bo']), ('std14', cd['aif1.4']),
                     ('std20', cd['aif20']), ('prag', cd['prag']), ('erg20', ce['erg20'])]:
        out[key] = r3(arr)
    col = {k: i for i, k in enumerate(cd['order'])}
    tips = []
    for i, name in enumerate(cd['tip_names']):
        av = cd['avoid'][i]
        if av[col['oracle']] - av[col['prag']] < 0.01:
            continue
        central, lo, hi = (float(v) for v in cd['tip_vals'][i])
        tips.append(dict(code=str(name), central=central, lo=lo, hi=hi,
                         prag=round(float(av[col['prag']]), 3), std20=round(float(av[col['aif20']]), 3),
                         erg20=round(float(ce['avoid_erg20'][i]), 3), oracle=round(float(av[col['oracle']]), 3)))
    out['tips'] = tips
    (HERE / 'src' / 'climate.json').write_text(json.dumps(out, separators=(',', ':')), encoding='utf-8')


if __name__ == '__main__':
    main()
