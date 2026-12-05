# Real-Time Traffic Incident Detection

A computer vision system that watches fixed road camera video and raises alerts for four
incident types: **stopped vehicle**, **accident**, **wrong-way driving** and
**congestion**. A vehicle detector I fine-tuned on UA-DETRAC feeds a multi-object
tracker; rule-based event logic turns tracks into alerts; a FastAPI service runs one
pipeline per camera, stores alerts with a short video clip and pushes them to a live
dashboard; Prometheus metrics, a drift monitor and a labelling and retraining loop keep
an eye on the model once it is deployed. One camera runs in real time (33 FPS end to end
at 960x540) on a laptop CPU, without a GPU.

**Where it stands:** detection, tracking, the runtime and the service work and are
measured. Accident detection, now a gradient boosted trees classifier over track
features, finds 11 of 32 held-out crashes on the right vehicles at 2 false alarms per
hour; stopped-vehicle detection finds only 1 of 7 held-out stopped vehicles. Wrong-way
detection (tested on synthetic reversals) and congestion detection work on simple
scenes, and wrong-way detection still raises many false alarms at busy junctions. The
numbers and their causes are below and in [docs/RESULTS.md](docs/RESULTS.md).

![Demo: annotated traffic video with tracked vehicles and an alert](docs/figures/demo.gif)

A UA-DETRAC clip that plays backwards from 60 s, so traffic suddenly drives against the
lane directions the system learned in its first 30 s; the wrong-way alert is the
magenta box. The full demo (66 s) is built with
`python -m incident_detection.pipeline.demo`: wrong way, congestion, a rollover at a
junction from the held-out videos that the evaluation detected, and two crash clips
from the tuning videos (in the last one the alert is on a pickup stopped behind the
crash, not on the crashed cars). The clips were picked after the evaluation to show each
event type and are not a measure of accuracy.

## How it works

```mermaid
flowchart LR
    cam[Camera or video file] --> reader[Frame reader<br/>thread, drop-oldest queue]
    reader --> det[Detector<br/>YOLO26 nano, ONNX Runtime]
    det --> trk[Tracker<br/>BoT-SORT]
    trk --> store[Track store<br/>speed, heading, history]
    store --> rules[Event rules<br/>stopped, accident classifier,<br/>wrong way, congestion]
    rules --> alerts[Alerts<br/>SQLite, WebSocket, MP4 clip]
    alerts --> dash[Dashboard]
    det --> metrics[Prometheus metrics]
    metrics --> drift[Drift monitor<br/>PSI]
    drift --> queue[Labelling queue]
    queue --> ls[Label Studio]
    ls --> retrain[Retraining]
    retrain --> registry[MLflow model registry]
    registry -. production model .-> det
```

- **Detection:** YOLO26 nano fine-tuned on UA-DETRAC (car, bus, van, truck), exported to
  ONNX and run with ONNX Runtime on the CPU (OpenVINO FP32 and INT8 exports are
  benchmarked too).
- **Tracking:** BoT-SORT without camera motion compensation (the cameras are fixed),
  chosen over ByteTrack and full BoT-SORT by IDF1 and speed.
- **Events:** rules over track kinematics, with a small gradient boosted trees
  classifier deciding whether a vehicle that has just stopped crashed. Speeds are
  measured in box heights per second, so one set of thresholds works near and far from
  the camera and at any resolution. Lane directions and places where vehicles normally
  stop are learned from the traffic itself, so a new camera needs only a road outline.
  Alerts that overlap in space and time are grouped into one incident.
- **Service:** FastAPI with one worker thread per camera, alerts in SQLite, live push
  over WebSocket, an MJPEG stream and a 10 s H.264 clip per alert.
- **Monitoring:** Prometheus metrics and a Grafana dashboard; drift in the detector's
  outputs is measured with the Population Stability Index and triggers sampling of
  uncertain frames for labelling; a retrained model is promoted only if it is better on
  both the old and the new test data.

The reasoning behind each part is in [docs/DESIGN.md](docs/DESIGN.md).

## Results

| what | measured on | result |
|---|---|---|
| Vehicle detection, mAP50-95 (all classes as one) | UA-DETRAC test split, 5,625 images | **0.624** fine-tuned nano (COCO-pretrained nano without fine-tuning: 0.562) |
| Detection by class, mAP50-95 (car, bus, van, truck) | same | 0.449 (truck AP50-95 only 0.228, see Limitations) |
| Tracking (BoT-SORT, no camera motion compensation) | 40 UA-DETRAC test sequences, 56,167 frames | MOTA 0.718, IDF1 0.794, HOTA 0.693 |
| End to end on the CPU (Core Ultra 7 155H), 960x540 | 15 s of a test video after lane learning | **33.6 FPS** (target 20); detector alone 14.4 ms per frame |
| Accident, held-out videos | 32 crashes in CADP clips, 52 videos (28 minutes) | **11 found** on the right vehicles (recall 0.34), 1 false alarm (2.2 per hour) |
| Stopped vehicle, held-out videos | 7 labelled events | 1 found (recall 0.14), 6 false alarms (12.9 per hour) |
| Wrong way, held-out videos | 4 synthetic events (the end of a video played backwards, so all traffic reverses at once: an easy case) | 3 found, 18 false alarms (38.8 per hour) |
| Congestion, held-out videos | 2 labelled events | 1 found, 2 false alarms |

An incident is the vehicle or vehicles that cause it plus the vehicles stopped because
of it; every label has a box around the causing vehicles, and an alert counts only if it
is raised in the label's time window about a vehicle in that box. Alerts about the
traffic stopped behind a crash are part of the incident, neither detections nor false
alarms. The event set has 85 labelled events in 95 videos, split by source video; all
rule settings and the accident classifier were selected on the 43 tuning videos (with
grouped cross-validation for the classifier), and the 52 held-out videos were scored
once. The targets for stopped vehicles and accidents were recall 0.5 and under 20 false
alarms per hour: both meet the false alarm target and miss the recall target. 12 of the
18 wrong-way false alarms come from one junction video.

UA-DETRAC films each place in several sequences. The classifier's extra junction
videos come only from camera sites with no held-out video; in the first version 8 of
them did not. Retraining without them also moved the selected setting to two scoring
steps in a row (the same false alarms over fewer hours of video crossed the selection
limit), and the held-out accident result went from 13 found with 8 false alarms to 11
found with 1; the two changes cannot be told apart in one held-out run. Three UA-DETRAC sites still have videos
in both parts (none with a crash or stopped-vehicle label); the held-out figures without
those videos are in [docs/RESULTS.md](docs/RESULTS.md#camera-sites).

mAP50-95 is the detection average precision averaged over box-overlap thresholds from
0.5 to 0.95; MOTA, IDF1 and HOTA are the standard multi-object tracking scores
(detection and identity errors combined, identity consistency, and their balance). Each
is explained in [docs/RESULTS.md](docs/RESULTS.md).

All numbers are measured on this project's test data and machine; the full tables,
the method behind each and an error analysis are in [docs/RESULTS.md](docs/RESULTS.md).

## Quick start

Requirements: Python 3.11, FFmpeg on the `PATH`, and the data described in
[docs/DATA.md](docs/DATA.md). **Trained weights are not distributed**, so the first step
is to train the detector on UA-DETRAC (about 1.2 hours on a 4 GB laptop GPU; the
commands are under [Reproducing the results](#reproducing-the-results)) and export it.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows, Git Bash: source .venv/Scripts/activate
pip install -e ".[dev]"
cp .env.example .env               # set TID_DATA_ROOT (default ~/traffic-data)
# after training: put best.pt at $TID_DATA_ROOT/models/detector.pt, then
python -m incident_detection.detection.export   # writes the ONNX model the configuration loads
python -m incident_detection.data.videos --sequences MVI_40701 MVI_40742 MVI_40904  # the service's cameras
```

The accident rule also needs its classifier
(`$TID_DATA_ROOT/models/accident_classifier.joblib`), trained from the event evaluation
set with `evaluation.accident_model` (see [Reproducing the results](#reproducing-the-results)).
Without it the other three rules run as usual and the accident rule raises nothing,
with a warning in the log.

With a detector in place, any road video can be processed. Run the pipeline on a video
and write an annotated copy and the alerts:

```bash
python -m incident_detection.pipeline --source road.mp4 \
    --output annotated.mp4 --alerts alerts.jsonl
```

Run the service with the dashboard at <http://127.0.0.1:8000>:

```bash
python -m incident_detection.service
```

Prometheus metrics are at `/metrics`, drift scores at `/drift`, and the API is listed at
`/docs`. The service reads `configs/app.yaml`; set `TID_APP_CONFIG` to use another file.

### With Docker

```bash
TID_DATA_ROOT=/path/to/traffic-data docker compose up --build
```

This starts the service (port 8000), Prometheus (9090), Grafana with a provisioned
dashboard (3000) and MLflow (5000). **The Docker setup is untested:** Docker could not
be installed on the machine I built this on without administrator rights. The
Dockerfile passes `hadolint`; a test checks that the compose, Prometheus and Grafana
files fit together and that every Grafana query uses a metric the service exports; and
the service itself, with its `/metrics` endpoint and dashboard page, has run without
Docker. Prometheus and Grafana themselves have not been run.

## Adding a camera

1. Copy a scene file from `configs/scenes/`, set `camera_id`, `source` (file path or
   RTSP URL) and `frame_size`, and draw `road_polygon` around the carriageway.
2. Optionally add `congestion_regions` with a `capacity`, and `stop_allowed_zones` where
   standing vehicles are normal (bus stops, red-light queues).
3. Lane directions are learned automatically from the first 30 s of traffic. To fix them
   in the file instead, run
   `python -m incident_detection.scene.calibrate --scene <file> --seconds 120`.
4. Add the file to `scenes` in `configs/app.yaml` and restart the service.

## Reproducing the results

```bash
# data: UA-DETRAC as described in docs/DATA.md; CADP clips for the event set
python scripts/data/download_cadp.py --out $TID_DATA_ROOT/raw/cadp
python -m incident_detection.data.build                    # UA-DETRAC to YOLO format
python -m incident_detection.data.densify --class-name truck --step 3
python -m incident_detection.detection.train --model yolo26n.pt --name ft_yolo26n_frz_truck3 \
    --data $TID_DATA_ROOT/datasets/detrac_yolo_dense/data_train_truck3.yaml \
    --epochs 30 --patience 30 --batch 12 --workers 4 --freeze 10 --optimizer SGD --lr0 0.002
python -m incident_detection.evaluation.run_detection --weights <best.pt> --name <run>
cp $TID_DATA_ROOT/runs/detect/ft_yolo26n_frz_truck3/weights/best.pt $TID_DATA_ROOT/models/detector.pt
python -m incident_detection.retraining.registry register \
    --weights $TID_DATA_ROOT/models/detector.pt --promote   # production model for the service
python -m incident_detection.evaluation.tracking cache && python -m incident_detection.evaluation.tracking evaluate
python -m incident_detection.data.videos --sequences     $(grep -rohE 'videos/MVI_[0-9]+' data/events/videos.csv configs/scenes | cut -d/ -f2 | sort -u)
python -m incident_detection.evaluation.event_clips        # event set: CADP cuts, reversed videos
python -m incident_detection.evaluation.events cache
python -m incident_detection.evaluation.tune               # tuning videos only; rewrites configs/events.yaml
python -m incident_detection.evaluation.accident_model negatives   # junction negatives for the classifier
python -m incident_detection.evaluation.accident_model features
python -m incident_detection.evaluation.accident_model train       # grouped cross-validation, threshold, model
python -m incident_detection.evaluation.events evaluate --split heldout
python -m incident_detection.detection.export              # ONNX, OpenVINO FP32 and INT8
python -m incident_detection.evaluation.runtime --sizes 640 480
python -m incident_detection.pipeline.demo
```

Detector training and evaluation runs log their parameters and metrics to MLflow under
`$TID_DATA_ROOT/mlruns`, which also holds the model registry; the other steps write JSON
result files under `$TID_DATA_ROOT/eval/`.

## Retraining loop

```bash
python -m incident_detection.retraining.labelstudio export   # queued frames -> Label Studio tasks
# review the tasks in Label Studio, export JSON
python -m incident_detection.retraining.labelstudio import --export export.json
python -m incident_detection.retraining.retrain --new-data $TID_DATA_ROOT/datasets/new_labels
```

A candidate is promoted to production only if it beats the current model on both the
UA-DETRAC test split and the new test frames. The loop has run end to end once as a
plumbing check (the candidate was correctly not promoted), but not yet on reviewed
labels; see [docs/DESIGN.md](docs/DESIGN.md#retraining-loop).

## Project structure

```
configs/            application, model, event threshold and per-camera scene files
dashboard/          static dashboard page (HTML, CSS, JavaScript)
data/events/        event evaluation set: video list, labelled events, camera sites
docker/             Dockerfile, Prometheus and Grafana configuration
docs/               data, design and results
scripts/data/       resumable downloads of the raw datasets, camera-site matching
scripts/check.sh    lint, format, workflow and test checks to run before a commit
.github/workflows/  continuous integration (ruff and pytest)
src/incident_detection/
    data/           UA-DETRAC conversion and statistics
    detection/      detector interface, training, export
    tracking/       tracker wrapper, track store and kinematics
    scene/          scene geometry, lane direction calibration
    events/         the four rules and the event engine
    pipeline/       frame reader, per-frame pipeline, clips, demo
    service/        FastAPI service, camera workers, alert store
    monitoring/     Prometheus metrics, drift, labelling queue
    retraining/     Label Studio round trip, retraining, model registry
    evaluation/     detection, tracking, event and runtime evaluation
tests/              unit and integration tests (synthetic data, no model needed)
```

## Limitations

- **Accident recall is 0.34.** Most missed crashes are seen and scored by the
  classifier, but below the threshold that keeps false alarms under 15 per hour on the
  tuning videos; in a few, the tracker never follows a crashed vehicle from moving to
  stopped. The classifier is trained on 34 crashes, and crashes that involve only
  motorcycles are out of reach because the detector has no motorcycle class.
- **Stopped vehicles are mostly missed** (1 of 7 held-out): a vehicle is only flagged
  as the head of a queue that formed after it stopped, and several of the labelled ones
  stopped among slowing traffic. Its settings were chosen on only 2 tuning labels, which
  is too few to tune it further; that needs more labelled stopped vehicles from fixed
  cameras (the AI City anomaly track or similar).
- **Wrong-way false alarms at junctions.** Small distant vehicles turning through lane
  cells learned from one direction; the filters for them exist but were not enabled,
  because the tuning videos gave no evidence for them.
- **Small evaluation set.** 85 labelled events in 49 minutes of video, the crashes from
  CADP news footage labelled by eye, the 6 wrong-way events made by playing videos
  backwards.
- **Drift monitoring is unvalidated for false flags.** It reacts clearly to blur;
  darkening could not be told apart from normal variation at the window lengths I could
  test, and on short clips it also flags unchanged cameras; the deployed windows are longer
  than any clip I have, so their false-flag rate is unknown. The flag only selects
  frames for labelling.
- **One camera per process in real time.** Three cameras on one laptop CPU run at about
  10.5 FPS each, dropping 58 percent of their frames; event accuracy at that rate is
  unmeasured.
- **Trucks** are detected poorly (test AP50-95 0.228). The training data has few of
  them, and adding more frames around the existing trucks did not help on test; the
  selected model trades truck accuracy (0.308 in the run without the extra frames) for
  the class-agnostic score it was selected on.
- **Docker untested** (see above).
- **Pending on my side:** labelling my own generalisation set of 300 frames from
  footage the detector never saw (prepared, with pre-annotations, see
  [docs/LABELLING.md](docs/LABELLING.md)), a first retraining round on reviewed labels,
  and running the Docker setup.

## Licence and credits

Code: MIT, see [LICENSE](LICENSE).

Data is not redistributed. UA-DETRAC: Wen et al., *UA-DETRAC: A New Benchmark and
Protocol for Multi-Object Detection and Tracking*, CVIU 2020. CADP: Shah et al., *CADP:
A Novel Dataset for CCTV Traffic Camera based Accident Analysis*, AVSS 2018, for
non-commercial research use only. Detector built on Ultralytics YOLO26; tracking with
Ultralytics' ByteTrack and BoT-SORT implementations. Ultralytics is licensed under
AGPL-3.0, so a deployment that includes it, including one offered over a network, has to
meet that licence's terms (or use an Ultralytics commercial licence), whatever the
licence of this repository's own code. Licence details per
dataset are in [docs/DATA.md](docs/DATA.md).
