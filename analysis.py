"""Train and evaluate a simple expected-goals model on fictional soccer shots."""
import argparse
import csv
from itertools import product
import math
from pathlib import Path
import random
import sqlite3


def create_data(db):
    rng = random.Random(77)
    db.executescript("""
    CREATE TABLE matches (id INTEGER PRIMARY KEY, home TEXT, away TEXT);
    CREATE TABLE shots (id INTEGER PRIMARY KEY, match_id INTEGER REFERENCES matches(id),
        side TEXT, distance REAL, lateral REAL, body TEXT, goal INTEGER);
    """)
    clubs = ("Cedar FC", "Valley FC", "Summit FC", "River FC")
    for match in range(1, 81):
        home, away = rng.sample(clubs, 2)
        db.execute("INSERT INTO matches VALUES (?, ?, ?)", (match, home, away))
        for side in ("home", "away"):
            for _ in range(rng.randrange(8, 16)):
                x = round(rng.uniform(4, 32), 1)
                y = round(rng.uniform(-24, 24), 1)
                body = "header" if rng.random() < .22 else "foot"
                distance = math.hypot(x, y)
                logit = 1.15 - .12 * distance - .035 * abs(y) - .75 * (body == "header")
                goal = int(rng.random() < 1 / (1 + math.exp(-logit)))
                db.execute("INSERT INTO shots VALUES (NULL, ?, ?, ?, ?, ?, ?)",
                           (match, side, x, y, body, goal))


def bucket(shot):
    distance = math.hypot(shot["distance"], shot["lateral"])
    zone = 0 if distance < 12 else 1 if distance < 20 else 2
    return zone, abs(shot["lateral"]) <= 8, shot["body"]


def fit(shots):
    totals = {key: [0, 0] for key in product(range(3), (True, False), ("header", "foot"))}
    base = sum(s["goal"] for s in shots) / len(shots)
    for shot in shots:
        stats = totals[bucket(shot)]
        stats[0] += shot["goal"]
        stats[1] += 1
    # Each bucket borrows the equivalent of ten shots at the training-wide rate.
    return base, {key: (goals + 10 * base) / (count + 10)
                  for key, (goals, count) in totals.items()}


def brier(scored):
    return sum((prediction - goal) ** 2 for prediction, goal in scored) / len(scored)


def calibrate(scored):
    result = []
    for low, high in zip((0, .10, .20, .35), (.10, .20, .35, 1.01)):
        group = [(p, g) for p, g in scored if low <= p < high]
        if group:
            result.append((f"{low:.0%} to {'100%' if high > 1 else format(high, '.0%')}",
                           len(group), sum(p for p, _ in group) / len(group),
                           sum(g for _, g in group) / len(group)))
    return result


def write_report(out, db, heldout, base, model, train_count):
    predictions = [(model[bucket(s)], s["goal"]) for s in heldout]
    db.execute("CREATE TABLE predictions (shot_id INTEGER PRIMARY KEY, xg REAL)")
    db.executemany("INSERT INTO predictions VALUES (?, ?)",
                   [(s["id"], p) for s, (p, _) in zip(heldout, predictions)])
    teams = db.execute("""
        SELECT CASE s.side WHEN 'home' THEN m.home ELSE m.away END AS team,
               COUNT(*), SUM(s.goal), SUM(p.xg)
        FROM predictions p JOIN shots s ON p.shot_id = s.id
        JOIN matches m ON m.id = s.match_id
        GROUP BY team ORDER BY SUM(p.xg) DESC
    """).fetchall()
    with (out / "team_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["team", "shots", "goals", "expected_goals"])
        writer.writerows((t, n, g, round(x, 3)) for t, n, g, x in teams)
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["match", "shot", "depth_m", "lateral_m", "body", "goal", "xg"])
        for s, (p, _) in zip(heldout, predictions):
            writer.writerow([s["match_id"], s["id"], s["distance"], s["lateral"],
                             s["body"], s["goal"], round(p, 5)])

    # Show the first held-out match so the example is reproducible.
    match_id = heldout[0]["match_id"]
    circles = "".join(
        f'<circle cx="{25 + s["distance"] * 12:.1f}" cy="{260 + s["lateral"] * 9:.1f}" '
        f'r="{4 + p * 18:.1f}" fill="{ "#ffd166" if g else "#90dcff" }" opacity=".78"/>'
        for s, (p, g) in zip(heldout, predictions) if s["match_id"] == match_id
    )
    base_score = brier([(base, s["goal"]) for s in heldout])
    model_score = brier(predictions)
    team_rows = "".join(f"<tr><td>{t}</td><td>{n}</td><td>{g}</td><td>{x:.2f}</td></tr>"
                        for t, n, g, x in teams)
    cal_rows = "".join(f"<tr><td>{label}</td><td>{n}</td><td>{p:.1%}</td><td>{g:.1%}</td></tr>"
                       for label, n, p, g in calibrate(predictions))
    (out / "report.html").write_text(f"""<!doctype html><html lang="en">
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Soccer Shot Analytics</title><style>
body{{font:16px system-ui;background:#10251e;color:#f1fff7;margin:40px auto;padding:0 18px;max-width:900px}}
h1{{font-size:42px}} a{{color:#a8ebff}} table{{border-collapse:collapse;width:100%}}
th,td{{text-align:left;padding:10px;border-bottom:1px solid #486c5c}} svg{{width:min(100%,520px);display:block}}
</style><h1>Soccer Shot Analytics</h1>
<p>Fictional matches · {train_count:,} training shots · {len(heldout):,} held-out shots</p>
<h2>Does shot context beat a constant prediction?</h2>
<p>Brier score (lower is better): <strong>{model_score:.4f}</strong> for the model
versus <strong>{base_score:.4f}</strong> for the training average.</p>
<p>The model groups shots by distance, position across the goal and contact type.
Matches 1–60 train the model; matches 61–80 evaluate it.</p>
<h2>Shot map · Match {match_id}</h2>
<svg viewBox="0 0 440 520" role="img" aria-label="Shot locations, with the goal at left">
<rect x="25" y="10" width="405" height="500" fill="#184b38" stroke="#ade5c7"/>
<path d="M25 227 H12 V293 H25 M25 95 H223 V425 H25" fill="none" stroke="#ade5c7"/>
{circles}</svg><p>Gold = goal. Blue = no goal. Larger dots mean higher estimated xG.
Both teams' shots are oriented toward the goal on the left.</p>
<h2>Team totals on held-out matches</h2>
<table><thead><tr><th>Team</th><th>Shots</th><th>Goals</th><th>xG</th></tr></thead>
<tbody>{team_rows}</tbody></table>
<h2>Calibration by prediction band</h2>
<table><thead><tr><th>xG band</th><th>Shots</th><th>Average predicted</th><th>Observed goal rate</th></tr></thead>
<tbody>{cal_rows}</tbody></table>
<p>Empty bands are omitted. Small groups can have unstable observed rates.</p>
<p><a href="team_summary.csv">Team summary CSV</a> · <a href="predictions.csv">Shot predictions CSV</a></p>
<p>This demonstrates model evaluation on generated data only. It does not estimate real player ability.</p>
</html>""", encoding="utf-8")
    print(f"Test Brier: model={model_score:.4f}; baseline={base_score:.4f}")
    print(f"Open {out / 'report.html'} in your browser.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(":memory:") as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        create_data(db)
        train = db.execute("SELECT * FROM shots WHERE match_id <= 60 ORDER BY id").fetchall()
        test = db.execute("SELECT * FROM shots WHERE match_id > 60 ORDER BY id").fetchall()
        base, model = fit(train)
        write_report(args.output, db, test, base, model, len(train))


if __name__ == "__main__":
    main()
