# Tracker with Kalman motion prediction

Goal: a vehicle hidden for a moment (a tree, a pole, another car) keeps its box and its track ID,
so the flash history and the alert survive the occlusion instead of restarting from zero.

Code: `src/tracking.py` (`IouTracker`, same `update()` / `predict()` API as before, so the dev
runner, debug viewer and profiler work unchanged). DL Streamer uses `gvatrack` and is not affected.

## How it works

```
every frame:   predict each track's box one frame ahead (constant velocity)
detector run:  1) match detections to the PREDICTED boxes by IoU (greedy, iou_match)
               2) 2nd pass for confirmed tracks IoU missed: nearest centre, similar size
               3) matched   -> Kalman update, box = detection, missed = 0, hits += 1
                  unmatched -> missed += 1 (size frozen on the first miss)
                  new det   -> new track
reported:      matched now, or missed <= coast_frames (confirmed) / short_coast_frames (new)
```

- **Kalman filter** (`BoxKalman`): state `(cx, cy, w, h, vcx, vcy, vw, vh)`, constant velocity,
  dt = 1 frame. Process and measurement noise scale with the box size (`kalman_pos_std`,
  `kalman_vel_std`, as in SORT/DeepSORT), so near and far vehicles behave alike.
- **Coasting**: a confirmed track (>= `min_hits_to_coast` matches) the detector misses keeps moving
  along its prediction for `coast_frames` (30, ~1 s). An unconfirmed one only for
  `short_coast_frames` (6, the old behaviour), so a one-off false box leaves no 1 s ghost while a new
  vehicle's short dropouts are still bridged (no TTAL loss).
- **Size freeze**: when a vehicle drives behind something, its box shrinks; that would teach the
  filter "the vehicle is getting smaller". The size velocity is zeroed on the first miss.
- **Re-association**: a vehicle reappearing next to the prediction (IoU too low) is re-matched by
  centre distance <= `reassoc_dist` x its full size before the occlusion, widened the longer it was
  hidden, with a size check (0.25x-2x).
- **Frame edge**: with `frame_size` (passed by the dev runner) predicted boxes are clipped to the
  frame (the JSON validator requires it) and tracks that leave the frame are dropped.
- Tracks are forgotten after `max_missed_frames` (45, ~1.5 s).

## Config (`tracker:` in config.yaml)

| Key | Default | Meaning |
|---|---|---|
| `iou_match` | 0.3 | min IoU between predicted box and detection |
| `max_missed_frames` | 45 | forget a track after this many detector misses (~1.5 s) |
| `coast_frames` | 30 | report a missed confirmed track this long (~1 s) |
| `short_coast_frames` | 6 | ... and an unconfirmed one this long |
| `kalman` | true | motion prediction on/off |
| `min_hits_to_coast` | 3 | matches before a track counts as confirmed |
| `reassoc_dist` | 0.5 | 2nd-pass gate, centre distance / vehicle size (0 = off) |
| `kalman_pos_std` / `kalman_vel_std` | 0.05 / 0.00625 | filter noise as a fraction of box size |

Old behaviour: `kalman: false`, `coast_frames: 6`, `short_coast_frames: 6`,
`max_missed_frames: 15`, `reassoc_dist: 0`.

## Tests

`tests/test_tracking.py` (pure tracker, no video):

- parked car coasts through a short dropout with the same box and ID (old test, kept);
- coasting stops after the window;
- a car driving 8 px/frame hidden for 20 frames: the box follows it (< 12 px off) and the car
  comes back with the same ID; the old tracker gives it a new ID;
- a one-off detection coasts only `short_coast_frames`;
- predicted boxes stay inside the frame and the track ends when the vehicle has left;
- `predict()` (detector skipped) moves the box;
- reappearing off the prediction is re-matched by centre distance.

(The comparison script was removed once the Kalman tracker was chosen; it is in git history,
commit `49b8390`.) `scripts/compare_trackers.py clips/*.mp4 [--device GPU] [--video]` ran the detector once per
frame, feeds the old and the new tracker (each with its own flash state) and writes
`out/compare_trackers.md`: alert frames, first alert, alert gaps, distinct IDs, short tracks,
predicted boxes per frame. `--video` writes `out/trackers/<clip>_{old,kalman}.mp4`
(green = detected box, orange `pred` = predicted box).

## Results so far (synthetic 1080p clips, i5-13420H CPU)

A flashing bus driving behind a "tree"; real dashcam clips not tested yet.

| Clip | Tracker | Alert frames / 300 | First alert | Distinct IDs |
|---|---|---|---|---|
| hidden ~1.3 s | old | 81 | 20 | 5 |
| hidden ~1.3 s | Kalman | **142** | 20 | **4** |
| hidden ~3 s (longer than the 1.5 s memory) | old | 139 | 20 | 3 |
| hidden ~3 s | Kalman | **175** | 20 | 3 |
| no occlusion | both | 280 | 20 | 3 |

Cost: ~0.5 ms/frame for 8 vehicles (old: ~0.07 ms).

## Known limitations

- **Partial occlusion biases the prediction**: while the vehicle slides behind the obstacle the
  detector sees only the visible part, whose centre moves slower; the predicted box then lags behind
  the real vehicle (visible in the `--video` output).
- **Two boxes on one reappearing vehicle**: the old ID can stay on a partial box while a new ID
  takes the full vehicle; the new ID then needs its own flash history (~11 frames without alert in
  the synthetic test).
- A vehicle hidden longer than `max_missed_frames` gets a new ID (by design).
- Coasting boxes are analysed by the flash logic too; their roof band shows the obstacle, which is
  static, so it does not create flashing on its own.
