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

The values below are the starting values each rule was designed with. Several were
changed by tuning (a stopped vehicle's maximum speed 0.05; wrong way's cosine -0.7 over
3 s; for accidents the overlap 0.05, the moving window 1 s, the minimum box height 0.08
of the frame height and the queue radius 12 box heights); the deployed values are in
`configs/events.yaml` and RESULTS.md.

**Stopped vehicle.** Speed below 0.1 heights per second for 10 s, with total drift under
half a box height. A vehicle in a queue is normal, so the rule is suppressed inside
a zone where stopping is normal, inside a congestion region that is congested, and
when at least two
other slow vehicles are in the same region (a queue at a red light that does not reach
the congestion count). The suppression is what the red-light unit test checks.

**Wrong-way driving.** The track must be in a lane zone with a known direction, moving
(above 0.3 heights per second), and its heading must point against the zone (cosine below
-0.5) in each of three sub-windows over at least 2 s and 2 box heights of travel. Asking
for all sub-windows rather than the average stops a turning vehicle, whose heading sweeps
through the opposite direction only briefly, from triggering.

**Accident.** A crash has no single visual signature, so several triggers propose a
candidate and a confirmation step decides:

- sudden deceleration: a moving vehicle (above 0.5 heights per second) loses more than
  70 percent of its speed within 0.5 s;
- collision: two boxes overlap (IoU above 0.1) while they were closing in on each other
  faster than 0.5 heights per second;
- abnormal shape: the box aspect ratio moves more than 60 percent from the track's median
  (a vehicle on its side or spinning);
- abnormal heading: a moving vehicle points more than 60 degrees away from its lane.

A candidate is confirmed when at least one involved vehicle then stays stopped for 3 s
**while the traffic around it does not**: if two or more other vehicles within a few box
heights (the queue radius: 5 at the start, 12 after tuning) are also slow, the stop is
a queue, not a crash. Candidates that share a vehicle
are merged so that one crash is one event, and confidence grows with the number of
distinct triggers.

The first version had no queue check, and on the tuning videos its best F1 was 0.037,
almost all of it false alarms at junctions: braking hard into a queue and then standing still
passes every other test, and the boxes of queued cars overlap in perspective. Two more
conditions came out of the same analysis. Vehicles shorter than a set fraction of the
frame height are ignored, because a pixel of jitter on a car 16 px tall reads as a large
change of speed. And a sudden deceleration must follow sustained motion, measured over a
longer window than the drop itself. All three are parameters tuned like the others.

**Congestion.** Per congestion region: at least `capacity` vehicles and a mean speed
below 0.3 heights per second, sustained for 15 s; it ends when the condition has been
false for 15 s. Both durations are the engine's debounce and end grace.

## Threshold tuning

The event set is split by video into a tuning part and a held-out part before any rule
was run on it. Thresholds were changed only by looking at the tuning part; the held-out
part was scored with the final values only (twice, before and after fixing how alert
times are measured, with the same counts). Tuning is a small grid search per rule over
the parameters that matter most for that rule, picking the setting with the best F1 on
the tuning videos and, between equals, the one closest to the starting values. The
final values are in `configs/events.yaml` and listed in RESULTS.md.

An event prediction counts as correct if its alert is raised between 3 s before the
labelled start and 3 s after the labelled end. Rules have built-in durations (a stopped
vehicle needs 10 s before it can exist), so measuring only the distance between start
times would penalise the definition rather than the detection; the median delay between
the labelled start and the alert is reported separately. Each event records both when
its condition began (`start_ts`) and when the alert went out (`raised_ts`); the
difference is the rule's debounce.

The labels have no position, so this match is by time only and can credit an alert
about a different vehicle, especially on CADP clips, whose labels last until the end of
the clip. Every matched alert was therefore also checked by eye on the frame where it
was raised (`data/events/credit_checks.csv`), and RESULTS.md reports both counts.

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
- Replace the hand-set accident triggers with a small classifier on track features,
  trained on more crash footage than the few clips available here.
- Run the detector on several cameras in one batch to use the CPU better.
