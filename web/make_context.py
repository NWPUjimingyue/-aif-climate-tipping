"""Writes web/src/context.json, the climate records of the explorer's overview, from data/context/:
NOAA GlobalTemp annual means (shifted from the 1901-2000 to the 1850-1900 baseline), NOAA GML Mauna Loa
annual mean CO2, and the Global Carbon Budget 2026 fossil CO2 emissions as compiled by Our World in Data;
and the public auction records of data/public/ for the Public data module."""
import csv
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent / 'data' / 'context'


def series(name, col):
    rows = list(csv.DictReader(open(DATA / name)))
    return [int(r['year']) for r in rows], [float(r[col]) for r in rows]


def main():
    ty, tv = series('noaa_globaltemp_annual.csv', 'anomaly_vs_1901_2000_C')
    base = sum(v for y, v in zip(ty, tv) if 1850 <= y <= 1900) / sum(1 for y in ty if 1850 <= y <= 1900)
    tv = [round(v - base, 3) for v in tv]
    cy, cv = series('maunaloa_co2_annual.csv', 'co2_ppm')
    ey, ev = series('gcb_world_fossil_co2.csv', 'co2_Mt')
    for ys in (ty, cy, ey):
        assert ys == list(range(ys[0], ys[0] + len(ys))), 'years must be consecutive'
    out = {'temp': {'y0': ty[0], 'v': tv, 'lo': min(tv), 'hi': max(tv), 'base': round(base, 4)},
           'co2': {'y0': cy[0], 'v': [round(v, 2) for v in cv]},
           'emis': {'y0': ey[0], 'v': [round(v / 1000, 3) for v in ev]}}
    pub = HERE.parent / 'data' / 'public'
    rg = list(csv.DictReader(open(pub / 'rggi_auctions.csv')))
    cq = list(csv.DictReader(open(pub / 'caqc_joint_auctions.csv')))
    share = lambda sold, off: round(min(1.0, float(sold) / float(off)), 4)
    out['public'] = [
        {'id': 'rggi', 'x': [float(r['clearing_price']) for r in rg], 'a': [share(float(r['quantity_sold']) - float(r['ccr_sold']), r['quantity_offered']) for r in rg],
         't': [r['date'] for r in rg]},
        {'id': 'caqc', 'x': [float(r['current_price']) for r in cq], 'a': [share(r['current_sold'], r['current_offered']) for r in cq], 't': [r['date'] for r in cq]},
        {'id': 'caqcadv', 'x': [float(r['advance_price']) for r in cq], 'a': [share(r['advance_sold'], r['advance_offered']) for r in cq], 't': [r['date'] for r in cq]},
    ]
    (HERE / 'src' / 'context.json').write_text(json.dumps(out, separators=(',', ':')), encoding='utf-8')
    print('temperature', ty[0], ty[-1], 'max', max(tv), 'in', ty[tv.index(max(tv))], '| CO2', cy[0], cy[-1], cv[-1], '| emissions', ey[0], ey[-1], round(ev[-1] / 1000, 2))


if __name__ == '__main__':
    main()
