"""Epizod tablosu + host kümeleri (K32, K34) + temas aralıkları (K46).

hosts    : özne + epizod süresince özneyle saldırı akışı olan İÇ karşı taraflar
contacts : {host: (ilk, son)} — özne için (epizod başı, epizod sonu); karşı taraf için özneyle saldırı akışlarının
           ilk başlangıcı ve son bitişi (Zeek final akışları).
"""
from __future__ import annotations

import ipaddress
import os
import pathlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
NETS = {"cic2017": ipaddress.ip_network("192.168.10.0/24"), "cic2018": ipaddress.ip_network("172.31.64.0/18"),
        "ctu13": ipaddress.ip_network("147.32.0.0/16")}
DSDIR = {"cic2017": "cic-ids2017", "cic2018": "cse-cic-ids2018", "ctu13": "ctu-13"}  # K69: CTU-13 dış doğrulama


def day_key(ds, day):
    return day.split("-")[0].lower() if ds == "cic2017" else day


def episodes_with_hosts(ds: str, days: list[str], delta: int = 900, attempted: bool = False) -> pd.DataFrame:
    """attempted=True: K17r duyarlılığı (attempted akışlar saldırı; episodes_<ds>_d<Δ>_att.parquet)."""
    e = pd.read_parquet(ROOT / "labels/episodes" / f"episodes_{ds}_d{delta}{'_att' if attempted else ''}.parquet")
    att_cls = ["attack", "attempted"] if attempted else ["attack"]
    d = DSDIR[ds]
    out = []
    for day in days:
        ed = e[e["day"] == day_key(ds, day)]
        if ed.empty:
            continue
        f = pq.read_table(ROOT / f"features/flow/{d}/zeek/{day}.parquet",
                          columns=["m_kind", "m_cls", "m_a", "m_b", "m_t_start", "m_t_last"]).to_pandas()
        f = f[(f["m_kind"] == "final") & f["m_cls"].isin(att_cls)]
        for r in ed.itertuples():
            m = f[((f["m_a"] == r.subject) | (f["m_b"] == r.subject)) & (f["m_t_start"] >= r.start - 1) & (f["m_t_start"] <= r.end + 1)]
            other = np.where(m["m_a"] == r.subject, m["m_b"], m["m_a"])
            internal = set()
            for ip in set(other):
                try:
                    a = ipaddress.ip_address(ip)
                    if a.version == 4 and a in NETS[ds]:
                        internal.add(ip)
                except ValueError:
                    pass
            contacts = {r.subject: (float(r.start), float(r.end))}
            if internal:
                g = m.assign(other=other)
                g = g[g["other"].isin(internal)].groupby("other").agg(lo=("m_t_start", "min"), hi=("m_t_last", "max"))
                contacts.update({h: (float(v.lo), float(v.hi)) for h, v in g.iterrows()})
            out.append(dict(ep_id=f"{day_key(ds, day)}|{r.group}|{r.subject}|{r.episode}", day=day, group=r.group,
                            subject=r.subject, t0=float(r.start), t_end=float(r.end), hosts={r.subject} | internal,
                            n_hosts=1 + len(internal), contacts=contacts))
    return pd.DataFrame(out)
