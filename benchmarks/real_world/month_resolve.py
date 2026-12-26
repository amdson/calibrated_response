"""Resolve the month questions: prices, weather and game results from public data, the rest from hand annotations.

    python -m benchmarks.real_world.month_resolve      # writes month_outcomes.json
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .days import daily
from .month_questions import ASOF, CITY, END, QUESTIONS, START
from .people import CACHE

HERE = os.path.dirname(os.path.abspath(__file__))


def _json(url, tag):
    path = os.path.join(CACHE, "month", tag + ".json"); os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        r = subprocess.run(["curl", "-sfL", "-m", "60", "-A", "Mozilla/5.0", url], capture_output=True, text=True, check=True).stdout; json.loads(r); open(path, "w").write(r)
    return json.load(open(path))


def price(ticker, how, k):
    p = daily(ticker, "2026-10-20", END); base = [c for d, c in p if d <= ASOF][-1]; win = [(d, c) for d, c in p if START <= d <= END]; c = [x for _, x in win]
    ref = k if how.endswith("abs") else k * base; v = {"last": c[-1], "max": max(c), "min": min(c)}[how.split("<")[0].split(">")[0]]
    return v > ref if ">" in how else v < ref, f"{ticker}: 30 Oct {base:.4g}, {how.split('<')[0].split('>')[0]} {v:.4g} (last bar {win[-1][0]}), threshold {ref:.4g}"


def weather(city, what):
    label, la, lo = CITY[city]; u = lambda a, b: f"https://archive-api.open-meteo.com/v1/archive?latitude={la}&longitude={lo}&start_date={a}&end_date={b}&daily=temperature_2m_max,precipitation_sum&timezone=auto"
    h = _json(u("1991-01-01", "2020-12-31"), f"wx_{city}_normal")["daily"]; n = _json(u("2026-11-01", "2026-11-30"), f"wx_{city}_2026")["daily"]
    key = "temperature_2m_max" if what == "warm" else "precipitation_sum"; now = np.array(n[key], float)
    nov = np.array([x for d, x in zip(h["time"], h[key]) if d[5:7] == "11"], float); assert len(now) == 30 and not np.isnan(now).any()
    a, b = (now.mean(), nov.mean()) if what == "warm" else (now.sum(), nov.sum() / 30)
    return a > b, f"{label}: {a:.1f} against a 1991-2020 average of {b:.1f}"


def games(league, team, need):
    path, season = ("football/nfl", 2026) if league == "nfl" else ("basketball/nba", 2027)
    j = _json(f"https://site.api.espn.com/apis/site/v2/sports/{path}/teams/{team}/schedule?season={season}&seasontype=2", f"{league}_{team}"); w = g = 0
    for e in j["events"]:
        d = (dt.datetime.fromisoformat(e["date"].replace("Z", "+00:00")) - dt.timedelta(hours=5)).date().isoformat(); c = e["competitions"][0]
        if START <= d <= END and c["status"]["type"]["completed"]:
            me = next(t for t in c["competitors"] if t["team"]["abbreviation"] == team); them = next(t for t in c["competitors"] if t is not me)
            s, o = float(me["score"]["value"]), float(them["score"]["value"]); g += 1; w += 1 if s > o else .5 if s == o else 0
    return w / g >= need, f"{team}: {w:g} wins in {g} games"


def main():
    f = {"px": price, "wx": weather, "nfl": lambda *a: games("nfl", *a), "nba": lambda *a: games("nba", *a)}
    auto = {n: r for n, (_, _, r) in QUESTIONS.items() if r[0] != "manual"}
    def one(it):
        n, r = it
        try:
            v, note = f[r[0]](*r[1:]); return n, {"answer": bool(v), "source": note}
        except Exception as e:
            return n, {"answer": None, "source": f"FAILED {type(e).__name__}: {str(e)[:80]}"}
    with ThreadPoolExecutor(4) as ex:
        out = dict(ex.map(one, auto.items()))
    p = os.path.join(HERE, "month_answers.json"); hand = json.load(open(p)) if os.path.exists(p) else {}
    out |= {n: hand.get(n, {"answer": None, "source": "not annotated"}) for n in QUESTIONS if n not in auto}
    json.dump(out, open(os.path.join(HERE, "month_outcomes.json"), "w"), indent=1); return out


if __name__ == "__main__":
    o = main(); bad = {n: v["source"] for n, v in o.items() if v["answer"] is None}
    print(sum(v["answer"] is not None for v in o.values()), "resolved;", len(bad), "open:", {k: v for k, v in bad.items() if "FAILED" in v})
