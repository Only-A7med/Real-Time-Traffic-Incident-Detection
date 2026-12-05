# Design

This document explains how the system is put together and why. Measured numbers live in
[RESULTS.md](RESULTS.md); dataset preparation is in [DATA.md](DATA.md).

## Overview

```
camera / video file
      |
      v
FrameReader (thread, drop-oldest queue) ----> ClipBuffer (last 10 s, JPEG)
      |                                             |
      v                                             |
Detector (OpenVINO / ONNX Runtime / PyTorch)        |
      |                                             |
      v                                             |
Tracker (BoT-SORT, no camera motion compensation)  |
      |                                             |
      v                                             |
TrackStore (history and kinematics)                 |
      |                                             v
EventEngine (four rules, event lifecycle) --> alerts: SQLite, WebSocket, MP4 clip
      |
      v
Prometheus metrics --> drift monitor --> labelling queue --> retraining --> model registry
```

Each camera runs this chain in its own worker thread inside one FastAPI process. A
detector instance is shared by all workers of a process, with its calls serialised by a
lock because the Ultralytics predictor is not safe to call from two threads at once; trackers, track stores and event
engines are per camera.

## Frame reading

The reader runs in its own thread and hands frames to the worker through a queue of four
frames. For a live source the queue drops the oldest frame when it is full: if processing
falls behind, the system skips frames rather than building up lag, so an alert always
refers to what the camera sees now. For a file read offline (evaluation, demo) nothing is
dropped. Timestamps come from the frame index and the source frame rate, so every rule
works in seconds, not frames, and a 25 fps camera and a 30 fps camera use the same
thresholds.

## Detection

A YOLO26 nano model fine-tuned on UA-DETRAC (four classes: car, bus, van, truck). The
reasons for the nano size, the fine-tuning recipe and the comparison with the pretrained
COCO model are in RESULTS.md. The detector sits behind a small interface
(`predict_array(frame) -> (N, 6)`) so PyTorch, ONNX Runtime and OpenVINO variants are
interchangeable; the exported variants use dynamic input shapes, so a 960x540 frame is
letterboxed to 640x384 instead of being padded to a 640x640 square.

The detection threshold in the pipeline is low (0.1). The tracker uses low-confidence
detections in its second association step to keep tracks alive through partial
occlusion, and applies its own higher threshold (0.25) before starting a new track.

## Tracking

BoT-SORT through Ultralytics' implementation, fed from the detection array so any
detector backend can drive it, with its camera motion compensation switched off. The
track buffer (how long a lost track can be recovered) is set in seconds and scaled to
the video's frame rate.

I compared ByteTrack, BoT-SORT and BoT-SORT without camera motion compensation on the 40
UA-DETRAC test sequences (table in RESULTS.md) and chose by IDF1 and speed, because the
event rules depend on a vehicle keeping one identity for many seconds more than on any
single box. Full BoT-SORT estimates the camera's motion between frames with sparse
optical flow on the whole image, which costs about 5 ms per frame. For a fixed camera
there is no motion to compensate; without it BoT-SORT runs as fast as ByteTrack and had
the best IDF1 and HOTA of the three, with slightly more identity switches than full
BoT-SORT. Its gain over ByteTrack comes from its Kalman filter, which tracks box width
and height directly rather than aspect ratio and so suits vehicles that grow as they
approach. Re-identification by appearance is off: it needs a second network per box.

## Track store and kinematics

Every track keeps a bounded history of boxes and timestamps. From it:

- **Velocity** is the least-squares slope of the box centre over a short window, which
  is robust to a single jittery box, unlike a difference of two positions.
- **Speed** is normalised by box height: heights per second. A car 100 px tall near the
  camera and a car 20 px tall far away moving at the same real speed get the same
  normalised speed, so one threshold works across the depth of the image and across
  camera resolutions without calibrating metres.
- **Heading** is the unit vector of the velocity; it is undefined below a minimum speed,
  because the direction of a nearly stationary box is noise.
- **Zone membership** uses the bottom-centre of the box, the point closest to where the
  vehicle touches the road. The box centre of a tall bus can sit over the next lane.

Tracks are only considered by the rules once they are 1 s old and inside the road
polygon; this removes most short-lived false detections.

## Scene configuration

Each camera has a YAML file with a road polygon, lane zones with an expected direction,
congestion regions with a capacity, zones where stopping is normal (`stop_allowed_zones`), and
per-rule threshold overrides. Setting up a camera by hand only requires the road polygon.
Lane directions are learned: the calibration script (or the pipeline itself during its
first 30 s) collects headings of moving tracks, splits the road into a grid of cells and
keeps the cells whose headings agree (dominant direction with at least 80 percent
consistency and 30 samples). Cells with two-way or turning traffic are left out, which
means wrong-way detection is simply not applied there instead of raising false alarms.

## Event rules

All four rules implement one interface: given the time and the current tracks, return
the set of active *signals* (what is true right now). A shared event engine turns signals
into events with a lifecycle:

- **debounce**: a signal must hold for this long before the event starts;
- **end grace**: an event ends only after its signal has been absent this long;
- **cooldown**: after an event ends, the same subject cannot raise the same event type
  again for this long;
- a pending signal may drop out for up to 1 s without resetting its debounce clock, so a
  single missed detection does not restart a 15 s congestion count.

Keeping the lifecycle out of the rules makes the rules short, testable conditions and
makes their behaviour on flicker identical.

**Incidents.** One crash used to produce a handful of alerts: an accident for the car
that hit, stopped-vehicle events for both cars, and more for the traffic stopped behind
them. The engine now groups stopped-vehicle and accident events into *incidents*: an
event whose area overlaps an active incident's area (grown by half its size) within 20 s
of that incident's last activity joins it instead of raising its own alert. Only the
first event of an incident raises an alert; the later ones are attached to it, and an
accident joining a stopped-vehicle incident upgrades the incident to an accident (the
service and dashboard show it as one alert with a changed type).

**Scene memory.** Each camera learns two things about its own scene from the tracks as
it runs, on a 9 x 16 grid (`scene/memory.py`). A *normal-stopping* cell is one where at
least two different vehicles have stood for 3 s or more and later driven off: a stop
line, a bus stop. A crash is a place where vehicles stop and stay, so it never becomes
one. A *junction* cell is one with plenty of moving traffic (40 samples or more) whose
headings do not agree. Nothing has to be drawn by hand, and the memory keeps growing for
as long as the camera runs; in the evaluation it starts empty for every video.

The values below are the starting values each rule was designed with. The deployed
values, selected on the tuning videos only, are in `configs/events.yaml` and RESULTS.md.

**Stopped vehicle.** Speed below 0.1 heights per second for 10 s, with total drift under
half a box height. Most stopped vehicles are waiting, so what matters is where a vehicle
is in its queue:

- in a queue (two or more other slow vehicles within 6 box heights), a vehicle with
  another stopped vehicle ahead of it (along the direction it was driving before it
  stopped) never raises on its own; with only one slow neighbour the vehicle is judged
  as if alone;
- the front vehicle of a queue raises only if it stopped at least 1 s before the
  vehicles behind it, so the queue built up behind it; the queue is attached to its
  alert;
- the front vehicle, or a vehicle stopped alone, is ignored if its own cell or the next
  one ahead is a learned normal-stopping zone or a junction, or a configured
  `stop_allowed_zone`, or if it is in a congested region (a jam is reported as congestion).

Before this the rule was suppressed whenever two other slow vehicles were near, which
also suppressed the very incidents it should find: a broken-down vehicle soon has a
queue behind it. Two filters came from the tuning false alarms: boxes shorter than a set
fraction of the frame height are not judged (a few pixels of jitter on a distant car
hide whether it is standing or crawling), and boxes touching the top, left or right edge
of the frame are not judged (mostly cars parked at the border, cut off). The bottom edge
is kept, because a crash close to the camera is often cut off there.

**Wrong-way driving.** The track must be in a lane zone with a known direction, moving
(above 0.3 heights per second), and its heading must point against the zone (cosine below
-0.5) in each of three sub-windows over at least 2 s and 2 box heights of travel. Asking
for all sub-windows rather than the average stops most turning vehicles, whose heading
sweeps through the opposite direction only briefly. Three optional filters target the
false alarms seen on the held-out junctions in the first evaluation: a minimum box
height, a minimum number of learned lane cells before the rule arms, and skipping a
track whose heading keeps rotating the same way over the window (a turning arc). They
are parameters like the others; on the tuning videos none of them changed the result,
so tuning left them off (RESULTS.md).

**Accident.** Hand thresholds on single cues did not survive new cameras: braking at a
red light looks like a sudden stop, a bus passing in front of a car looks like two boxes
colliding, a car turning at a junction looks like an abnormal heading. On the held-out
videos the tuned hand rule raised 175 false alarms per hour. So the rule now only decides
*when to look*, and a small classifier decides.

A vehicle becomes a *candidate* when it is slow now (under 0.3 heights per second) after
having moved at 0.5 heights per second or more in the last 6 s. Every 0.5 s each
candidate is described by 20 window features (`events/accident_features.py`):

- its own motion: speed before, speed now, the fraction of speed lost, the hardest
  deceleration, how long it has been stopped, the change of heading and of box shape;
- its most overlapping neighbour (the partner): their overlap, how fast they were
  closing, whether the partner stopped too and how sharply;
- the traffic around it: how many neighbours there are and what share is slow, how many
  of them stopped *after* it did, whether it is the head of its queue;
- the place: a learned normal-stopping zone or junction ahead, the cosine to the lane
  direction;
- whether its track was stitched (below) and across how long a gap.

A gradient boosted trees classifier (scikit-learn's `HistGradientBoostingClassifier`,
depth 3, 200 iterations) turns the features into a probability. When it reaches the
threshold (for the number of scoring steps in a row set by `confirm_steps`), an accident
is raised for the vehicle and its partner and lasts while the vehicle stays stopped.
The model file lives in `$TID_DATA_ROOT/models/accident_classifier.joblib` with the list
of features it was trained on; a model trained on other features is refused, and without
a model the rule raises nothing and says so in the log.

Trackers often lose a vehicle in the impact, the moment the boxes merge, and start a new
track for it once it is at rest. That new track has never moved, so it would never be a
candidate. The rule therefore remembers tracks lost in the last 3 s; a new track that
starts within 1.5 box heights of where one was lost continues that track's history
(preferring a track lost while moving). On the tuning videos this raised the crashed vehicles
the classifier ever sees from 19 of the 34 crashes to 24.

How the classifier is trained and its threshold chosen is in
[Threshold tuning](#threshold-tuning).

**Congestion.** Per congestion region: at least `capacity` vehicles and a mean speed
below 0.3 heights per second, sustained for 15 s; it ends when the condition has been
false for 15 s. Both durations are the engine's debounce and end grace.

## Threshold tuning

The event set is split by source video into a tuning part and a held-out part before any
rule is run on it. Everything is selected on the tuning part only; the held-out part is
scored once with the final values. The rule thresholds come from a small grid search per
rule (`evaluation.tune`), picking the best F1 on the tuning videos and, between equals,
the setting closest to the starting values.

The accident classifier is trained by `evaluation.accident_model`:

1. Every tuning video, plus 11 UA-DETRAC junction sequences used nowhere else as extra
   negatives, is replayed through the real accident rule in recording mode, so the
   training rows are exactly the candidates the running service would score. A row is
   positive if its vehicle overlaps a labelled accident's box during the label's window,
   and left out if it is only part of a labelled incident (stopped behind it).
2. Grouped 5-fold cross-validation by source video: each fold's model is trained on the
   other folds, then the real rule with that model is replayed on the fold's videos and
   scored exactly like the evaluation, for each threshold from 0.2 to 0.95 and for one or
   two scoring steps in a row.
3. The kept setting has the highest recall over all folds among those under 15 false
   alarms per hour (below the 20 per hour target, because the rate is measured on about
   29 minutes of video): 0.9 with two steps in a row. The final model is then fitted on
   all tuning rows.

The extra negatives are filmed at camera sites that no held-out video comes from; the
training script refuses a negative sequence from a held-out site, because a classifier
that has seen a camera's traffic would make that camera's false alarm count look
better than it is (`evaluation.events.detrac_site`).

Selecting the threshold on event-level results rather than on per-row scores matters:
rows are correlated (one stopped car gives a row every 0.5 s), and what an operator sees
is alerts, not rows.

**Scoring.** A label is detected if an alert of an accepted type is raised between 3 s
before its start and 3 s after its end, about a vehicle overlapping the label's box. An
alert about a vehicle inside the label's region (stopped because of the incident) is
neither credited nor counted as a false alarm. An accident alert counts for a
stopped-vehicle label; the reverse does not. Rules have built-in durations (a stopped
vehicle needs 10 s before it can exist), so measuring only the distance between start
times would penalise the definition rather than the detection; the median delay between
the labelled start and the alert is reported separately. Each event records both when
its condition began (`start_ts`) and when the alert went out (`raised_ts`).

Before the labels had boxes, a match was by time only and could credit an alert about a
different vehicle; I checked every match by eye then (`data/events/credit_checks.csv`).
With boxes in the labels, the check is part of the scoring.

## Service

FastAPI, one process. At start-up it loads the application configuration, builds the
detector (the production model from the registry if one is configured, otherwise the
configured file) and starts one worker per camera. Alerts are stored in SQLite and pushed
to dashboard clients over a WebSocket; the worker thread hands messages to the event loop
with `call_soon_threadsafe`. Each worker keeps the last 10 s of annotated frames as JPEG
in memory; when an event starts, the frames from 5 s before are kept and the following
5 s are added, then a background thread encodes an H.264 MP4 with FFmpeg and records the
clip path on the alert.

The dashboard is one static page (HTML, CSS and JavaScript, no build step): MJPEG live
view, alert list with filters, clip player.

## Monitoring and drift

Prometheus metrics cover throughput (frames, FPS, dropped frames), latency per stage,
what the detector sees (detections per frame, mean confidence, share of low-confidence
detections), alerts by type, the model version and the drift scores.

Live accuracy cannot be measured without labels. What can be measured is whether the
detector's output still looks as it did: the distribution of confidences, of detections
per frame and of box heights. The drift monitor compares a rolling window of 3,000 frames
(two minutes at 25 FPS) with a reference using the Population Stability Index over ten quantile bins;
above 0.25 on any feature the camera is flagged.

The reference is not the same for every feature. Confidence is compared with the
detector's output on the UA-DETRAC test split. Detections per frame and box height are
compared with the camera's own first 9,000 frames (six minutes at 25 FPS), because they depend on the view and
the road: my first version compared them with the pooled test split too, and on the
running service all three test cameras were flagged within a minute, with PSI above 3
for detections per frame, on the very videos the reference came from. A single camera
simply covers a few of the pooled bins. The window and baseline lengths are set from the
traffic-light cycle (one to two minutes), not fitted to data: the clips available here
are under three minutes long, too short to measure how often an unchanged camera is
flagged. RESULTS.md has the measurements I could make.

This is a proxy with known limits. Night falling, rain, a moved or zoomed camera and a
dirty lens all shift these distributions, and those are the situations in which the
detector is most likely to be wrong. But a shift can be harmless (a quiet road at night
has fewer detections and is still detected well), and a model can degrade without any
shift (it confidently detects the wrong things). The flag is therefore used to decide
which frames are worth labelling, not as a measurement of accuracy.

## Retraining loop

While a camera is flagged, frames that contain detections between 0.25 and 0.6
confidence (the ones the model is unsure about) are saved to a labelling queue, at most
one per camera every 2 s. An export script turns the queue into Label Studio tasks with
the model's boxes as pre-annotations; after review, an import script writes a YOLO
dataset, split by camera into training and test parts.

The retraining script fine-tunes the production model on the original training data plus
the new frames, then evaluates the candidate and the current model on two sets: the fixed
UA-DETRAC test split and the new labelled test frames. The candidate is registered in the
MLflow model registry either way, but promoted to the `production` alias only if it is
better on both: better on the new frames alone could mean it forgot the old cameras, and
better on the old split alone means the new labels did not help. The service resolves the
`production` alias at start-up.

The loop has not run on reviewed labels yet, because none exist (labelling is left to
me; see the README). It has run once end to end as a plumbing check, on a copy of the
registry: the service's labelling queue (780 frames) was exported, the model's own boxes
were accepted unchanged in place of a review, imported as 520 training and 260 test
frames, and the production model was fine-tuned for one epoch. The candidate scored
0.614 on the UA-DETRAC test split against 0.624 for the production model, so it was
registered and not promoted, as intended. The scores on the new frames are circular
(the labels are the current model's own boxes) and measure nothing; the queue frames
also come from UA-DETRAC test videos, which is fine for a plumbing check and would not
be for a real round (`$TID_DATA_ROOT/eval/retraining/smoke.json`).

## What I would change with more time

- Learn lane directions continuously rather than once, so a camera that is moved recovers
  without a restart.
- Train the accident classifier on more crash footage from fixed cameras; 34 crashes
  are the limit of what it can learn from now.
- Tidy three known rough edges of the accident rule, each left as it was evaluated: a
  lost track that reappears can stay on the list of lost tracks and later be joined to
  an unrelated new track; each accident key carries its time, so the engine's cooldown
  never applies to accidents (incident grouping hides most of the repeats); and when a
  stopped-vehicle incident is upgraded to an accident it keeps its earlier alert time,
  which can make the reported accident delay shorter than it was.
- Feed the configured accident settings into the classifier's cross-validation and
  feature recording instead of the defaults (the same today, since only the threshold
  is configured).
- Run the detector on several cameras in one batch to use the CPU better.
