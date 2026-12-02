# Vehicle-level answer key for the 26 labelled clips in `clips/`

Which vehicle in each test clip is an emergency vehicle (police, ambulance, fire service; lights on
or off), so a change can be scored on **"is the alert on the RIGHT vehicle?"**, not just
"did the clip raise an alert".

- `crops.csv`: every vehicle track the pipeline sees, sampled every 0.5 s: clip, track, frame,
  time, box (x0,y0,x1,y1, original-frame pixels). Made with `scripts/probe_extract.py --out out/answer_key`.
- `labels.csv`: one label per row of `crops.csv`: `emergency` (260), `not` (2105), `unsure` (41).
  Pre-labelled by grouping similar crops (`scripts/probe_embed.py`, `scripts/probe_label.py`),
  then checked by hand on the review page. Every vehicle in a `neg_` clip is `not`.

Score a setting (alerts are matched to the nearest labelled crop within +-0.5 s, box IoU >= 0.5):

```bash
uv run python scripts/eval_vehicles.py --tag base
uv run python scripts/eval_vehicles.py --tag test --set classifier.high=0.6 --compare base
```

Reports per clip: time from an emergency vehicle being visible to the first alert on it
(`ttal_right`), share of its visible time it is alerted (`right_cover`), and seconds of alerts on
ordinary vehicles (`wrong_s`). Clip-level scoring: `scripts/eval_clips.py`.
