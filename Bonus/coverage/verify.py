"""Independently audit prefix eligibility, missing edges and all six identification regions."""
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
ONE = pd.Timedelta(days=1)


def lp_max(eligible, edges, slots):
    """Continuous transport LP: unit track supply and missing-rank capacity per date."""
    pairs = [(track,date) for track,date in edges if track in eligible]
    if not pairs:
        return 0
    ids = {track:i for i,track in enumerate(sorted({track for track,_ in pairs}))}
    ds = sorted({date for _,date in pairs})
    date_row = {date:len(ids)+i for i,date in enumerate(ds)}
    count = len(pairs)
    incidence = csr_matrix((np.ones(2*count),([ids[a] for a,b in pairs]+[date_row[b] for a,b in pairs],
                                               list(range(count))*2)),shape=(len(ids)+len(ds),count))
    fit = linprog(-np.ones(count),A_ub=incidence,b_ub=[1]*len(ids)+[slots[d] for d in ds],
                  bounds=(0,1),method="highs")
    assert fit.success
    assert np.max(np.abs(fit.x-fit.x.round())) < 1e-8
    return int(round(-fit.fun))


def main():
    with ZipFile(next(HERE.parents[1].glob("Top50*.zip"))) as z:
        with ZipFile(io.BytesIO(z.read("Top50_v2_Stage1/data/source/Spotify_expanded_v173.zip"))) as raw_z:
            raw = pd.read_csv(raw_z.open("global_daily.csv"),parse_dates=["date"])
    flow = pd.read_csv(OUT/"enrollment_flow.csv.gz").set_index("track_id")
    led = pd.read_csv(OUT/"track_ledger.csv.gz",parse_dates=["prediction_date","label_end"]).set_index("track_id")
    # Reconstruct the eligibility test using only same-day release plus earlier observed history.
    first = raw.groupby("track_id").date.min()
    bydate = {d:g.set_index("track_id")["rank"].to_dict() for d,g in raw.groupby("date")}
    n_daily = raw.groupby("date").size().to_dict()
    start,end = raw.date.min(),raw.date.max()
    d7_ids = set()
    for ident,d1 in first.items():
        if d1 < start+90*ONE or d1+6*ONE > end:
            continue
        prefix = [d1+i*ONE for i in range(7)]
        if all(n_daily.get(d)==200 and bydate[d].get(ident,999)>50 for d in prefix):
            d7_ids.add(ident)
    assert d7_ids == set(led.index) == set(flow[flow.D7_decision.eq("enroll")].index)
    expected_edges = set()
    counts = {d:50-len([r for r in rows.values() if r<=50]) for d,rows in bydate.items()}
    for i in range(1,22):
        counts[end+i*ONE]=50
    sample=led[~led.official]
    for track,entry in sample.iterrows():
        dates=pd.date_range(entry.prediction_date+ONE,entry.label_end)
        ranks = [bydate.get(d,{}).get(track) for d in dates]
        possible = {d for d,r in zip(dates,ranks) if r is None and counts.get(d,50)>0}
        first_hit = next((j for j,r in enumerate(ranks,8) if r is not None and r<=50),None)
        expected = "positive" if first_hit is not None else "unknown" if possible else "negative"
        assert entry.label_status == expected and len(possible) == entry.unresolved_days
        if first_hit is not None:
            assert entry.first_observed_hit_day == first_hit
        if expected=="unknown":
            expected_edges.update((track,d) for d in possible)
    stored = pd.read_csv(OUT/"unknown_track_dates.csv",parse_dates=["date"])
    assert set(stored.itertuples(index=False,name=None)) == expected_edges
    summary = pd.read_csv(OUT/"bounds.csv")
    for row in summary.itertuples(index=False):
        q = led[led.role.eq(row.split)]
        if row.population=="mature_D7":
            q=q[q.mature]
        if row.population=="original":
            q=q[q.official]
        known = q[q.label_status.eq("positive")]
        unk = q[q.label_status.eq("unknown")]
        unrecorded = lp_max(set(unk.index),expected_edges,counts)
        hit = lp_max(set(unk[unk.alert.eq(1)].index),expected_edges,counts)
        miss = lp_max(set(unk[unk.alert.eq(0)].index),expected_edges,counts)
        assert (unrecorded,hit,miss) == (row.max_extra_positives,row.max_extra_tp,row.max_extra_fn)
        n,ktp=len(known),int(known.alert.sum())
        np.testing.assert_allclose([row.prevalence_lo,row.prevalence_hi,row.recall_lo,row.recall_hi],
                                   [n/len(q),(n+unrecorded)/len(q),ktp/(n+miss),(ktp+hit)/(n+hit)])
    out=dict(raw_ids=len(first),prefix_scoreable=len(led),additional_labels_checked=len(sample),
             feasible_track_date_edges=len(expected_edges),LP_verified_bound_rows=len(summary))
    (OUT/"independent_checks.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(out)


if __name__ == "__main__":
    if (Path(__file__).resolve().parents[1] / "release/frozen_files.json").is_file():
        raise SystemExit("Published snapshot. Use reproduce.py check, replay, or retrain.")
    main()
