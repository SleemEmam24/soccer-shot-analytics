# Soccer Shot Analytics

A reproducible expected goals (xG) project. An xG estimate of 0.20 means the
model assigns that shot a 20% chance of becoming a goal. The demo generates 80
fictional matches with a fixed random seed; no real player data is included.

## Run in VS Code on Mac

Open this folder in VS Code. Choose **Terminal → New Terminal**, then run:

```bash
python3 analysis.py
open output/report.html
```

Python 3.9+; no packages to install. The report includes a shot map, team
summaries, and a calibration table. CSV exports contain team totals and
individual held-out shot predictions.

## Model and evaluation

- **Data:** SQLite stores matches and their shots in separate tables. A SQL join
  combines team, match, shot and prediction data for reporting.
- **Model:** Group shots by distance to the center of goal, central versus wide
  position, and whether the shot was a header. Estimate each group's goal rate.
  Pull estimates for small groups toward the overall training rate, using ten
  equivalent observations at that rate to stabilize the probabilities.
- **Split:** Train on matches 1–60, evaluate on matches 61–80. Keeping matches
  together avoids mixing shots from the same match across train and test.
- **Baseline:** Assign every test shot the overall training goal rate.
  Compare both models using Brier score (mean squared probability error).
  Compare the predicted and observed rates in each band to see where the
  estimates are too high or too low.

The synthetic generator makes nearer shots more likely to score by design.
Performance on this dataset demonstrates the workflow, not real-world accuracy.
A next step would be adapting a permitted real shot dataset and measuring
whether the model generalizes to a season it has never seen.

You can preview a generated report before running Python by opening
`example/report.html` in your browser.
