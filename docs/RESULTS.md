# Results

Measured results of the vehicle detector, the trackers, the event rules and the CPU
runtime. Every metric here comes from a saved result file (hand checks, such as the
eye checks of event alerts, are described where they occur): detector metrics
(`$TID_DATA_ROOT/eval/<run>/metrics_test.json`, through
`python -m incident_detection.evaluation.report`), training runs' `results.csv`, and the
tracking, event and runtime files under `$TID_DATA_ROOT/eval/`, through
`python -m incident_detection.evaluation.system_report`. Detector training and
evaluation runs are also logged to MLflow; the tracking, event, runtime and service
results exist only as the files named in their sections.

## Setup

- **Data:** UA-DETRAC, the 40 official test sequences as the test split (5,625 images,
  63,323 boxes, every 10th annotated frame); training on 50 and validation on 10 of the
  60 official training sequences, split by sequence and stratified by weather. No
  sequence appears in two splits. Details in [DATA.md](DATA.md).
- **Classes:** car, bus, van, truck (UA-DETRAC "others" folded into truck).
- **Models:** Ultralytics YOLO26 nano and small, COCO-pretrained, fine-tuned at 640 px
  on an NVIDIA RTX A500 Laptop GPU (4 GB).
- **Zero-shot baseline:** the COCO nano model with COCO car, bus and truck mapped to
  ours. COCO has no van class, so its van AP is zero by construction.

## How the detector is scored

I wrote a small evaluator (`incident_detection.evaluation.detection`) instead of using
Ultralytics' validator alone, so that one piece of code scores the COCO model after
class mapping, the fine-tuned models, and any subset of images such as one weather
condition. It follows the validator's conventions: one-to-one matching by highest IoU
per class, COCO 101-point interpolated AP averaged over IoU 0.50 to 0.95, and precision
and recall at the confidence that maximises the mean F1 over classes. Predictions come
from `predict` with confidence 0.001, NMS IoU 0.7 and at most 300 detections per image.

Three views are reported:

- **4 classes:** the plain task.
- **Car, bus and truck, vans ignored:** van ground truth is removed, and so is any
  detection of a van or overlapping a van box at IoU 0.5 or more. This is the fair
  comparison with the COCO model, which cannot name a van and would otherwise be
  charged a false positive for every van it calls a car.
- **Class-agnostic:** every box is "vehicle". The incident rules downstream mostly need
  this one: a stopped vehicle is an incident whatever its class.

## Models in the tables

- `zero_shot_yolo26n`: COCO-pretrained nano, no training on UA-DETRAC.
- `ft_yolo26n`: first nano run, 50 epochs with patience 10; early stopping ended it at
  epoch 14, best epoch 4.
- `ft_yolo26n_e30`: 30 epochs without early stopping, weights from the epoch with the
  best validation mAP50-95 (epoch 7). My first choice of nano.
- `ft_yolo26n_frz`: improvement run (a). The first 10 layers (the backbone) frozen, SGD
  with a learning rate of 0.002, 30 epochs, batch 12.
- `ft_yolo26n_frz_truck3`: improvement run (b), **the detector the system uses**. As (a),
  with 990 extra training frames: every 3rd annotated frame that contains a truck, which
  raises the training truck boxes from 323 to 1,277.
- `ft_yolo26s`: small model, 50 epochs with patience 10; stopped at epoch 22, best
  epoch 12. Kept as a comparison.

The runs `ft_yolo26n`, `ft_yolo26n_e30` and `ft_yolo26s` used a batch from AutoBatch at 70 percent of GPU memory
and the optimizer Ultralytics picks (AdamW). All runs use image size 640, the standard
Ultralytics augmentation and seed 0, and every model is scored with the weights of its
best validation epoch.

The primary metric is **class-agnostic mAP50-95**: every box is "vehicle". The incident
rules do not depend on the vehicle class, so finding and placing vehicles is what
matters; the class tables are secondary.

### Overall (test split)

| model | mAP50 | mAP50-95 | precision | recall | class-agnostic mAP50-95 | Ultralytics val mAP50-95 (multi-label) |
|---|---|---|---|---|---|---|
| zero_shot_yolo26n | 0.499 | 0.347 | 0.775 | 0.494 | 0.562 | n/a |
| ft_yolo26n | 0.605 | 0.414 | 0.645 | 0.627 | 0.606 | 0.447 |
| ft_yolo26n_e30 | 0.590 | 0.401 | 0.678 | 0.555 | 0.597 | 0.422 |
| ft_yolo26n_frz | 0.670 | 0.469 | 0.657 | 0.675 | 0.621 | n/a |
| ft_yolo26n_frz_truck3 | 0.639 | 0.449 | 0.690 | 0.595 | 0.624 | n/a |
| ft_yolo26s | 0.659 | 0.466 | 0.789 | 0.617 | 0.637 | 0.494 |

### Car, bus and truck only

| model | mAP50-95, 4 classes | mean AP50-95 car/bus/truck | car/bus/truck, vans ignored: mAP50 | mAP50-95 |
|---|---|---|---|---|
| zero_shot_yolo26n | 0.347 | 0.462 | 0.698 | 0.485 |
| ft_yolo26n | 0.414 | 0.435 | 0.656 | 0.441 |
| ft_yolo26n_e30 | 0.401 | 0.404 | 0.618 | 0.410 |
| ft_yolo26n_frz | 0.469 | 0.500 | 0.735 | 0.506 |
| ft_yolo26n_frz_truck3 | 0.449 | 0.477 | 0.697 | 0.482 |
| ft_yolo26s | 0.466 | 0.475 | 0.692 | 0.478 |

### Per class

| model | car AP50 | car AP50-95 | bus AP50 | bus AP50-95 | van AP50 | van AP50-95 | truck AP50 | truck AP50-95 |
|---|---|---|---|---|---|---|---|---|
| zero_shot_yolo26n | 0.816 | 0.549 | 0.741 | 0.493 | 0.000 | 0.000 | 0.440 | 0.344 |
| ft_yolo26n | 0.864 | 0.595 | 0.815 | 0.533 | 0.479 | 0.350 | 0.262 | 0.178 |
| ft_yolo26n_e30 | 0.858 | 0.589 | 0.818 | 0.525 | 0.528 | 0.393 | 0.154 | 0.098 |
| ft_yolo26n_frz | 0.885 | 0.619 | 0.858 | 0.571 | 0.507 | 0.379 | 0.431 | 0.308 |
| ft_yolo26n_frz_truck3 | 0.885 | 0.624 | 0.866 | 0.579 | 0.489 | 0.364 | 0.316 | 0.228 |
| ft_yolo26s | 0.884 | 0.636 | 0.861 | 0.573 | 0.573 | 0.438 | 0.317 | 0.216 |
| test boxes | 51596 |  | 6548 |  | 3549 |  | 1630 | |

### mAP50-95 per condition

| model | sunny | cloudy | rainy | night |
|---|---|---|---|---|
| zero_shot_yolo26n | 0.370 | 0.326 | 0.340 | 0.321 |
| ft_yolo26n | 0.634 | 0.475 | 0.380 | 0.366 |
| ft_yolo26n_e30 | 0.638 | 0.456 | 0.354 | 0.363 |
| ft_yolo26n_frz | 0.594 | 0.433 | 0.475 | 0.435 |
| ft_yolo26n_frz_truck3 | 0.600 | 0.450 | 0.429 | 0.449 |
| ft_yolo26s | 0.654 | 0.506 | 0.417 | 0.440 |

### mAP50-95 per condition, car/bus/truck with vans ignored

| model | sunny | cloudy | rainy | night |
|---|---|---|---|---|
| zero_shot_yolo26n | 0.563 | 0.456 | 0.490 | 0.434 |
| ft_yolo26n | 0.684 | 0.497 | 0.403 | 0.450 |
| ft_yolo26n_e30 | 0.677 | 0.457 | 0.362 | 0.421 |
| ft_yolo26n_frz | 0.689 | 0.448 | 0.513 | 0.472 |
| ft_yolo26n_frz_truck3 | 0.698 | 0.479 | 0.457 | 0.493 |
| ft_yolo26s | 0.696 | 0.504 | 0.439 | 0.479 |

### Training

| run | epochs run | best epoch | val mAP50 | val mAP50-95 | training time (h) | GPU |
|---|---|---|---|---|---|---|
| ft_yolo26n | 14 | 4 | 0.783 | 0.599 | 0.785 | NVIDIA RTX A500 Laptop GPU |
| ft_yolo26n_e30 | 30 | 7 | 0.788 | 0.624 | 1.568 | NVIDIA RTX A500 Laptop GPU |
| ft_yolo26n_frz | 30 | 9 | 0.789 | 0.633 | 1.077 | NVIDIA RTX A500 Laptop GPU |
| ft_yolo26n_frz_truck3 | 30 | 14 | 0.767 | 0.616 | 1.221 | NVIDIA RTX A500 Laptop GPU |
| ft_yolo26s | 22 | 12 | 0.776 | 0.619 | 2.333 | NVIDIA RTX A500 Laptop GPU |

### Latency

| weights | device | threads | full predict mean (ms) | p95 (ms) | model only mean (ms) | frames per second |
|---|---|---|---|---|---|---|
| ft_yolo26n_e30 | cpu | 8 | 30.0 | 35.0 | 27.8 | 33.4 |
| ft_yolo26s | cpu | 8 | 68.9 | 81.4 | 66.4 | 14.5 |
| ft_yolo26n_e30 | NVIDIA RTX A500 Laptop GPU | 16 | 14.1 | 24.8 | 11.4 | 70.9 |
| ft_yolo26s | NVIDIA RTX A500 Laptop GPU | 16 | 18.2 | 26.3 | 15.2 | 54.8 |

Latency is one 640 px frame at batch 1 through PyTorch `predict`, the mean over 200
real test frames after 20 warm-up frames, on an idle machine (Intel Core Ultra 7 155H,
Windows power plan "Balanced"). "Full predict" includes pre- and post-processing.
**These detector-only figures are superseded by the runtime section below**, which
measures the deployed model in every runtime, alone and end to end (reading, detection,
tracking, rules and drawing). They are kept because they compare nano and small, and
were measured for `ft_yolo26n_e30`; the improvement runs have the same architecture and
size, so the same cost. That the PyTorch detector alone and the ONNX Runtime pipeline
both come to about 33 frames per second is a coincidence.
Training times are not strictly comparable: `ft_yolo26n` used 6 dataloader workers,
the others 4.

## What the numbers say

- **Fine-tuning is clearly better at finding vehicles.** Class-agnostic mAP50-95 goes
  from 0.562 for the COCO model to 0.597 to 0.624 for the fine-tuned nano models and
  0.637 for the small one. The COCO model was never shown UA-DETRAC's viewpoints, its
  small, distant vehicles, or its box conventions (vehicles partly hidden behind a bus
  still get a full box), and its recall is 0.494 against 0.555 to 0.675.
- **Naming the vehicle is a different matter.** With vans set aside, the first
  fine-tuned nano runs scored 0.410 to 0.441 on car, bus and truck, below the COCO
  model's 0.485, while being better at finding vehicles at all. I see three causes;
  run (a) below confirms the third. UA-DETRAC's categories do not match COCO's: "van"
  has no COCO counterpart, and "others" (here: truck) mixes lorries, tankers and unusual
  vehicles, so the fine-tuned model must learn new boundaries between classes from
  little data. Trucks are rare in training (323 boxes, 0.7 percent) and rain is
  under-represented (8 of 50 sequences), while COCO saw many of both. And a full
  fine-tune with AdamW over all layers overwrote much of what the COCO backbone knew:
  truck AP50-95 fell from 0.344 to 0.098 to 0.178.
- **Keeping the backbone fixed fixes most of that.** Run (a) freezes the first 10 layers
  and trains the rest with SGD at a low learning rate. It is the first fine-tuned nano to
  beat the COCO model on car, bus and truck (0.506 against 0.485), keeps truck at 0.308
  (COCO 0.344), lifts car, bus and truck in rain from 0.36 to 0.51 (COCO 0.49), and
  scores 0.469 on four classes, above the small model. The COCO features generalise better than what 50 sequences can
  teach; the head only needs to learn UA-DETRAC's classes and boxes.
- **More truck frames did not help trucks on test.** Run (b) adds 990 frames with trucks
  (four times the truck boxes). Truck AP50-95 on test fell to 0.228 against 0.308 for
  (a), and four-class mAP to 0.449. The extra frames are neighbours of frames already in
  the set, from the same 24 sequences, so they add repetition rather than new trucks; the
  model seems to have fitted those particular trucks. Class-agnostic mAP50-95 is about
  the same (0.624 against 0.621), and on car, bus and truck with vans ignored (b) is only
  level with the COCO model (0.482 against 0.485). I use (b) because the selection rule
  was the class-agnostic score on validation, where it is best.
- **Small against nano:** the small model is still the most accurate (0.637
  class-agnostic), for 2.3 times the CPU time. With the frozen-backbone recipe the nano
  is within 0.013 of it on the primary metric.

## Choosing the model: validation is a weak judge here

I select models on validation only and report test scores; choosing by test score would
make the test numbers optimistic. The rule: highest class-agnostic mAP50-95 on the
validation split (own evaluator), ties broken by car, bus and truck.

| model | val class-agnostic mAP50-95 | val car/bus/truck (vans ignored) | val 4 classes |
|---|---|---|---|
| ft_yolo26n_e30 | 0.746 | 0.634 | 0.604 |
| ft_yolo26n_frz | 0.736 | 0.627 | 0.599 |
| ft_yolo26n_frz_truck3 | **0.748** | 0.615 | 0.595 |

Run (b) is selected, by 0.002. That margin means little: the 10 validation sequences
hold only 35 truck boxes, and on validation the three runs are within 0.02 of each
other on every view, while on test (a) and (b) are 0.024 to 0.027 above `ft_yolo26n_e30`
class-agnostic and 0.048 to 0.068 above it on four classes. Validation did not see the
difference that the frozen backbone makes on the test cameras. A larger or more
varied validation split (moving truck-rich and rainy sequences into it) is the first
thing I would change.

## Trucks are under-represented

Truck is the weakest class in every fine-tuned model. The training split has 323 truck
boxes out of 48,386 (0.7 percent), the validation split 35, while the test split has
1,630. What I tried and what I would try next:

1. **Keep the COCO knowledge** (tried, run a): freezing the backbone and a low learning
   rate brought truck from 0.098 to 0.308 AP50-95.
2. **Sample truck frames more densely** (tried, run b): four times the truck boxes, from
   the same sequences, lowered truck on test to 0.228. Denser sampling of the same
   vehicles is not new data.
3. **Rebalance validation** so model selection is not decided by 35 boxes.
4. **Add truck images from another source** with a compatible licence.
5. **Merge classes if the use allows it.** The incident rules do not depend on class,
   and the class-agnostic score is what they rely on.

## Error analysis

The error analysis was done on `ft_yolo26n_e30` before the improvement round; the
patterns are properties of the data and hold for the other runs.
`python -m incident_detection.evaluation.errors --name ft_yolo26n_e30` counts errors at
the operating confidence that maximises mean F1 (0.25), draws the 20 test images with
the most errors, and saves examples of confident background detections.

| | reported nano (`ft_yolo26n_e30`) | small (`ft_yolo26s`) |
|---|---|---|
| false negatives | 14,492 | 12,015 |
| false positives: class confusion | 3,162 | 3,258 |
| false positives: poor localisation (IoU 0.1 to 0.5) | 2,943 | 2,159 |
| false positives: background (IoU < 0.1) | 2,259 | 2,053 |
| miss rate, box height < 20 px | 65.2% | 51.5% |
| miss rate, 20 to 40 px | 36.9% | 30.2% |
| miss rate, 40 to 80 px | 16.6% | 13.9% |
| miss rate, 80 px and more | 13.6% | 11.6% |
| miss rate sunny / cloudy / night / rainy | 10.3 / 15.8 / 24.4 / 33.1% | 10.0 / 13.3 / 20.7 / 26.4% |

Failure patterns, from the numbers and from looking at the worst images:

- **Hidden vehicles are labelled.** UA-DETRAC draws a full box for a vehicle that is
  completely behind a bus. These cannot be detected and show up as misses in clusters.
  18 of the 20 worst images come from two busy, rainy junction sequences (MVI_40864 and
  MVI_40903) where rows of cars pass behind articulated buses.
- **Small, distant vehicles.** The miss rate for boxes under 20 px is four to five times
  the rate for boxes of 80 px and more, mostly the far rows near the top of the frame.
- **Rain and night.** Rain raises the miss rate to 2.6 to 3.2 times that of sunny scenes:
  wet-road reflections, droplets and blur. Rain is also the least represented condition
  in training (8 of 50 sequences).
- **Class confusion** is the largest group of false positives: van against car, and
  truck against bus and van. Unusual vehicles are split or mislabelled (a tow truck
  was found as a car plus a separate box on its crane).
- **Unlabelled vehicles and two-wheelers.** 732 detections at confidence 0.5 or more
  overlap no labelled box (in 655 of 5,625 images). I checked 24 random ones by eye:
  16 are real vehicles without a label (cut off at the frame edge, at the edge of an
  ignore mask, or behind a bus), 6 are motorcycles, scooters or tricycle carts, which
  UA-DETRAC does not label, 1 is a roadside kiosk and 1 is unclear. An earlier sample
  of 24 from the first nano run gave 15, 7, 1 (a bus front found twice) and 1. So
  roughly two thirds of the confident "background" errors are vehicles the labels
  miss, which makes the reported precision somewhat pessimistic.

## Why these numbers are lower than Ultralytics `val`

For the first nano run, Ultralytics `val` on the test split reports mAP50-95 0.447, while
my evaluator gave 0.405. Same weights, same confidence (0.001), NMS IoU (0.7), maximum
detections (300), letterbox (640x384 for 960x540 frames) and resize method. Two
differences explained all of it:

1. **Matching rule (about 0.01).** My first version paired predictions and ground truth
   by highest IoU first, as an earlier Ultralytics release did. The current validator
   and the COCO protocol go in order of confidence: each detection takes the unmatched
   box it overlaps most. I switched to the COCO rule; a unit test checks it against
   the validator's matcher on random boxes. 0.405 became 0.414.
2. **Multi-label NMS (about 0.034).** `val` runs NMS with `multi_label=True`, so one box
   can be kept several times under different classes; `predict` keeps one class per
   box. In the saved `val` output, 90,659 of 448,904 boxes (20 percent) repeat a box
   under a second class, against 84 in mine. A second guess at the class can only raise
   AP, most for the easily confused classes (truck 0.178 becomes 0.250).

Scored by my evaluator, the `val` predictions give 0.448, matching `val`'s own 0.447,
so the gap is fully accounted for. I report single-label numbers as the main ones,
because the live pipeline gives each vehicle one class; the multi-label figure is shown
next to them.

## Tracking

Three trackers on the 40 UA-DETRAC test sequences (56,167 frames). The detector
(`ft_yolo26n_frz_truck3`, confidence 0.1) ran once and its output was cached, so every tracker
saw the same detections and the comparison measures association only. Boxes mostly
inside the benchmark's ignore regions are removed from both sides; all vehicle classes
count as one. MOTA and IDF1 match at IoU 0.5; HOTA averages over IoU 0.05 to 0.95.
"Tracker ms per frame" is the tracker alone on the CPU.

| tracker | MOTA | IDF1 | HOTA | DetA | AssA | ID switches | tracker ms per frame |
|---|---|---|---|---|---|---|---|
| ByteTrack | 0.695 | 0.781 | 0.669 | 0.627 | 0.718 | 1,620 | 1.35 |
| BoT-SORT | 0.718 | 0.790 | 0.690 | 0.648 | 0.741 | 1,190 | 6.12 |
| BoT-SORT, no camera motion compensation | 0.718 | **0.794** | **0.693** | 0.648 | **0.746** | 1,217 | **1.34** |

I use BoT-SORT without camera motion compensation. It has the best IDF1 and HOTA and is
as fast as ByteTrack: the compensation step (sparse optical flow over the whole frame)
costs about 5 ms per frame and has nothing to correct on a fixed camera. Full BoT-SORT
has 27 fewer identity switches over 56,000 frames, a difference too small to pay 5 ms
per frame for. Both BoT-SORT variants beat ByteTrack on every accuracy measure; the gain is in
association (AssA) and in detection (DetA), which I attribute to BoT-SORT's Kalman
state of box width and height, which follows vehicles that grow as they approach.

## Events

### Evaluation set

95 videos with 85 labelled events, split by source video before any rule was run on
them (the list, the labelling protocol and how each label was made are in
[DATA.md](DATA.md#event-evaluation-set) and `data/events/`):

| event | tuning | held-out | source |
|---|---|---|---|
| accident | 34 | 32 | CADP crash clips, one camera shot each, impact time and vehicles labelled by eye |
| stopped vehicle | 2 | 7 | CADP shots that start after a crash; UA-DETRAC, from the annotated tracks, checked by eye |
| wrong way | 2 | 4 | synthetic: UA-DETRAC videos that play backwards from a set time, so all traffic reverses at once; much easier than one wrong-way car among normal traffic |
| congestion | 2 | 2 | UA-DETRAC, from the annotated tracks and the rule's definition |
| videos (minutes) | 43 (20.9) | 52 (27.8) | the held-out part includes 13 videos with no crash or stopped vehicle (10 UA-DETRAC junction and road videos, 3 CADP junction shots) |

**What an incident is.** An incident is the vehicle or vehicles that cause it plus the
vehicles stopped because of it. Every label has a box around the causing vehicles and a
region that also covers the vehicles stopped because of them. An alert counts as a
detection only if it is raised between 3 s before the label's start and 3 s after its
end *and* is about a vehicle overlapping the label's box. An alert about a vehicle in
the region (a car queued behind the crash) is neither a detection nor a false alarm:
the car really is stopped, and its incident is already labelled. An accident alert also
counts for a stopped-vehicle label; the reverse does not. Alerts that overlap in space
and time are grouped into one incident with one alert before scoring (see
[DESIGN.md](DESIGN.md#event-rules)), so the queue behind a crash no longer produces a
dozen alerts.

This replaces my first evaluation, in which labels had a time but no position: matches
were by time only and I had to check each by eye, and the cars queued behind a crash
were false alarms. Under that evaluation the tuned hand rules found none of the
held-out stopped vehicles or accidents on the right vehicle, with 77.8 and 175 false
alarms per hour (27 labels in 15 minutes of held-out video; the numbers are kept in the
history of this file). Those labels were re-scored under the new definition and are
part of the set above.

### Selection on the tuning videos

Everything was selected on the tuning videos only; the held-out videos were scored once
per version of the settings, each time after the settings were final (the two versions
of the accident classifier are compared under [Camera sites](#camera-sites)).

| rule | parameter | value | how |
|---|---|---|---|
| stopped vehicle | maximum speed (heights per second) | 0.05 | grid search, best F1 |
| stopped vehicle | minimum box height (fraction of frame height) | 0.08 | same |
| stopped vehicle | margin at the top, left and right edges (fraction of frame size) | 0.01 | same |
| wrong way | maximum cosine to the lane direction, minimum duration | -0.7, 3 s | unchanged from the first tuning |
| wrong way | minimum box height, minimum lane cells, turning-arc test | off | the filters tie with the plain rule on the tuning videos (F1 0.80 either way), so the starting values stay |
| accident | classifier probability, steps in a row | 0.9, 2 | grouped cross-validation, below |
| congestion | (unchanged: mean speed 0.3, 15 s) | | |

The accident classifier (gradient boosted trees on 20 window features, see
[DESIGN.md](DESIGN.md#event-rules)) was trained on 3,696 candidate rows from the
tuning videos and 11 UA-DETRAC junction sequences used nowhere else (272 positive rows).
None of the 11 was filmed at the camera site of a held-out video (see
[Camera sites](#camera-sites) below). Grouped 5-fold cross-validation by source video,
with each fold's model replayed through the real rule and scored like the evaluation
(34 crashes, 0.488 h including the extra junction sequences):

| threshold | steps in a row | crashes detected | recall | false alarms per hour |
|---|---|---|---|---|
| 0.5 | 1 | 20 | 0.59 | 75.8 |
| 0.7 | 1 | 19 | 0.56 | 45.1 |
| 0.7 | 2 | 17 | 0.50 | 28.7 |
| 0.8 | 1 | 16 | 0.47 | 32.8 |
| 0.9 | 1 | 11 | 0.32 | 18.4 |
| **0.9** | **2** | **9** | **0.26** | **10.2** |
| 0.95 | 1 | 7 | 0.21 | 10.2 |
| 0.95 | 2 | 5 | 0.15 | 2.0 |

Out-of-fold area under the ROC curve 0.85, average precision 0.50 (per candidate row).
The rule I fixed beforehand keeps the highest recall under 15 false alarms per hour,
which is threshold 0.9 with two steps in a row. No setting reached both targets (recall
0.5 and under 20 false alarms per hour) on the tuning videos. The ceiling on recall is
the tracker: in 10 of the 34 tuning crashes the crashed vehicles are never candidates,
because no track follows them from moving to stopped, even after joining tracks lost in
the impact.

### Results

Held-out videos (52 videos, 0.464 h), scored once with the final settings:

| event | labelled | detected | missed | false alarms | precision | recall | false alarms per hour | median delay (s) |
|---|---|---|---|---|---|---|---|---|
| stopped vehicle | 7 | 1 | 6 | 6 | 0.14 | 0.14 | 12.9 | 30.2 |
| accident | 32 | 11 | 21 | 1 | 0.92 | 0.34 | 2.2 | 2.5 |
| wrong way | 4 | 3 | 1 | 18 | 0.14 | 0.75 | 38.8 | 3.1 |
| congestion | 2 | 1 | 1 | 2 | 0.33 | 0.50 | 4.3 | 41.9 |

4 alerts were about vehicles stopped behind a labelled incident and were left out of
both counts.

Against the targets for this round (recall at least 0.5 and under 20 false alarms per
hour, for stopped vehicles and accidents): **both meet the false alarm target and both
miss the recall target.** Accident recall is 0.34 (11 of 32), stopped-vehicle recall
0.14 (1 of 7, and that one is an accident alert on a crashed car at rest). The held-out
accident result agrees with the cross-validation estimate on the tuning videos (0.26 at
10.2 per hour); with 32 crashes, one crash moves recall by 3 points and one false alarm
moves the rate by 2 per hour.

Two held-out accident clips turned out, when I looked at the errors, to come from
cameras inside vehicles, which the labelling protocol excludes: one is a detection
(cadp_SW_nfYjhhTY), the other a miss (cadp_DVutb2SBnKo). I did not change held-out
labels after seeing the results; without those two clips the accident figures would be
10 of 30 (recall 0.33) and 1 false alarm in 0.452 h (2.2 per hour).

#### Camera sites

UA-DETRAC sequences are numbered by place: MVI_40851 to MVI_40855 were all filmed from
one bridge. I mapped all 40 UA-DETRAC test sequences to their camera site by matching
image features between the sequences' background frames and by eye (mostly the
sequence number without its last digit, with one exception;
[DATA.md](DATA.md#camera-sites)). None of the 60 training sequences, which the detector
was trained on, comes from a test site. The first
version of this evaluation split UA-DETRAC by sequence, not by site, and 8 of the
classifier's 19 negative sequences were filmed at the sites of held-out videos. I rebuilt
the negatives from the 11 sequences at other sites, retrained with the same fixed model
settings and the same selection rule on the tuning videos, and scored the held-out
videos once more:

| | first version | negatives from other sites only |
|---|---|---|
| negative sequences (hours of junction video in the cross-validation) | 19 (0.618 h with the tuning videos) | 11 (0.488 h) |
| cross-validation: chosen setting | 0.9, one step | 0.9, two steps in a row |
| cross-validation: recall, false alarms per hour | 0.32, 14.6 | 0.26, 10.2 |
| held-out accident: detected | 13 of 32 (0.41) | 11 of 32 (0.34) |
| held-out accident: false alarms | 8 (17.3 per hour) | 1 (2.2 per hour) |
| held-out stopped vehicle | 1 of 7, 6 false alarms | 1 of 7, 6 false alarms |

Two things changed at once, and one held-out run cannot separate them: the classifier
was trained without the 8 sequences, and the selected setting moved to two steps in a
row. The cross-validation shows why it moved. At 0.9 with one step, both versions raise
exactly 9 false alarms in cross-validation, but the new version has 0.13 h less video
to divide them by, so the rate rose from 14.6 to 18.4 per hour, over the 15 per hour limit, and the rule took the next setting under it.
Two steps in a row trade some recall for far fewer false alarms. Two crashes
fewer are found (lost: cadp_0IPAgFHyRVI, cadp_gAUl9fitiNI, cadp_u22EZEQVvU4; gained:
cadp_kv-u4ZiEGJA). Each version was scored on the held-out videos once, with
settings chosen on the tuning videos before that run.

The tuning videos still share a site with four held-out videos: MVI_40851_rev and
MVI_40855 (site MVI_4085x, tuning MVI_40853), MVI_40864 (MVI_4086x, tuning MVI_40863)
and MVI_40892 (MVI_4089x, tuning MVI_40891). None of them has a crash or stopped-vehicle
label; MVI_40851_rev has one synthetic wrong-way event. Held-out figures with and without
those four videos (3.7 minutes):

| event | all 52 videos (0.464 h) | without the 4 shared-site videos (0.402 h) |
|---|---|---|
| accident | 11 of 32, 1 false alarm (2.2 per hour) | 11 of 32, 0 false alarms (0.0 per hour) |
| stopped vehicle | 1 of 7, 6 false alarms (12.9 per hour) | 1 of 7, 4 false alarms (9.9 per hour) |
| wrong way | 3 of 4, 18 false alarms (38.8 per hour) | 2 of 3, 4 false alarms (9.9 per hour) |
| congestion | 1 of 2, 2 false alarms (4.3 per hour) | 1 of 2, 2 false alarms (5.0 per hour) |

The only remaining accident false alarm is on MVI_40864, and 14 of the 18 wrong-way
false alarms are on shared-site videos (12 on MVI_40892). Seeing the camera in tuning
did not make these videos easier: they hold most of the false alarms.

The stopped-vehicle settings were selected on 2 tuning labels (best F1 0.25), with only
that rule enabled during the search, so accident alerts, which can also detect a stopped
vehicle, were not part of it. That selection is weak evidence, and I left it unchanged
here. Two stopped-vehicle figures still moved with the new classifier, because accident
and stopped-vehicle alerts join one incident: the one held-out stopped-vehicle detection
is an accident alert, which now needs two steps, so its delay went from 29.6 to 30.2 s;
and on the tuning videos a crashed car (cadp_OeanBLnjHiM) that was an accident false
alarm is now a stopped-vehicle false alarm, so stopped-vehicle false alarms there went
from 4 to 5.

Tuning videos with the final settings, for reference: stopped vehicle 1 of 2 with 5
false alarms (14.4 per hour), wrong way 2 of 2 with 1, congestion 2 of 2 with 1 (0.348
h). The accident row on the tuning videos (22 of 34, no false alarms) is not a result:
the final classifier was trained on those videos, so the cross-validated figures above
are the honest estimate.

### False alarms and misses

Every held-out accident and stopped-vehicle error was looked at on frames from the video.
The breakdowns below come from those frames and from one-off diagnostic runs that are not
kept as result files: the classifier's scores on the crashed vehicles of each missed
crash, and the stopped-vehicle misses re-run with one condition switched off at a time.
None of it changed anything that was scored. The accident rows describe the first
version of the classifier (13 found, 8 false alarms); the retrained one misses three
more of those crashes, finds cadp_kv-u4ZiEGJA, and keeps one of the eight false alarms,
on MVI_40864.

Accident misses with the first classifier (19):

| cause | crashes | how I know |
|---|---|---|
| the classifier scored the crashed vehicle below 0.9 | 15 | the highest score on the crashed vehicles was 0.28 to 0.89 per crash, 0.7 or more for 10 of them (the closest: cadp_YSGhwU9XxuY 0.89, kv-u4ZiEGJA and uEbscoDZhDM 0.84) |
| no track follows a crashed vehicle from moving to stopped | 3 | no candidate row on the crashed vehicles: night glare and a vehicle tumbling out of the frame (T2PeqBcJn3E), a night crash in flood water (Ac4k5qc-fr0), a pickup tipping over behind a van close to the camera (EN-JKUXkwPQ) |
| alerted too early | 1 | cadp_nFpT2-RpAS8: a van stops in its lane and is flagged at 0.96 four seconds before a taxi runs into it; the alert lasts while the van stands, so the crash itself raises nothing new |

Stopped-vehicle misses (6): in 3 (MVI_40904, the parked tow truck; cadp_5IrqZnvHUsY;
cadp_hcSC-HittRM) the vehicle is not taken for the head of its queue: other vehicles
had stopped near it first, so the rule reads it as waiting behind them; with the queue
logic switched off all three are found. The other 3 (MVI_40905, the same tow truck;
cadp_HoL1qJYW4ho_b; cadp_YzocCFJIbCc) are missed whichever condition is switched off.

False alarms:

| event | count | cause |
|---|---|---|
| accident, first classifier | 8 | 5 at UA-DETRAC junctions: 3 on vehicles cut off by the frame edge (a bus at a stop on the left edge, two queued cars on the bottom edge), a police tow truck pulling up at the kerb, a car merging beside a van in dense traffic; 2 in a CADP shot where a crowd gathers around a wreck and a lorry and a bus pick their way through; 1 on the moving dashboard camera |
| accident, retrained | 1 | the car merging beside a van in dense traffic (MVI_40864), also one of the eight above |
| stopped vehicle | 6 | 4 on MVI_40793 at night: a lit roadside kiosk detected as a vehicle (twice), a car waiting in a queue half hidden by a lamp post (so the cars ahead of it are not seen), a car waiting to turn inside the junction; a car at the head of a queue near the left edge; a van waiting at a traffic island |
| wrong way | 18 | as in the first evaluation: 12 on MVI_40892, small distant vehicles turning through cells learned from one direction; the filters aimed at them were not enabled, because the tuning videos gave no reason to |
| congestion | 2 | long red-light queues that meet the definition but were not labelled as congestion |

What changed, and what did not. With incidents, positional scoring and the classifier,
the held-out accident false alarm rate went from 175 per hour in the first evaluation to
2.2 per hour in this one (on a larger held-out set), and 11 of 32 crashes are found on
the right vehicles, where the hand rules found none of theirs. The classifier is now the
bottleneck for recall: most missed crashes were seen and scored, but below the threshold
that kept false alarms under the limit on the tuning videos, and more labelled crashes
would help it more than another feature.
Stopped-vehicle detection is still poor: its false alarm rate fell from 77.8 to 12.9 per
hour, but it finds 1 of 7, and the queue-head logic misses vehicles whose queue formed
around them rather than behind them. The
wrong-way filters remain untested, because the tuning videos have only two wrong-way
events and no junction turning traffic that the filters would change.

## Runtime on the CPU

The default nano detector exported to ONNX and OpenVINO (FP32 and INT8) and run at 640
and 480 px, on an Intel Core Ultra 7 155H laptop CPU with the machine otherwise idle
(`python -m incident_detection.evaluation.runtime --sizes 640 480 --gpu-reference`,
saved in `$TID_DATA_ROOT/eval/runtime/benchmark.json`). The exports use dynamic input
shapes, so a 960x540 frame is letterboxed to 640x384 (or 480x288), not padded to a
square. INT8 was calibrated on 300 random training frames.

- **Accuracy:** test split (5,625 images), my evaluator, single-label, all vehicle
  classes as one ("vehicle") and the four classes.
- **Detector latency:** one frame at batch 1 including pre- and post-processing, mean
  and 95th percentile over 200 calls on 50 test frames after 20 warm-up calls.
- **End to end:** the whole pipeline on `MVI_40701` at 960x540: threaded frame
  reading, detection, tracking, the four event rules with tuned thresholds, and drawing
  the annotated frame. As in the service, the first 30 s are used to learn the lane
  directions (wrong-way detection is off until then); those frames are processed but
  not timed, and the remaining 375 frames (15 s) of the video are. That is a short
  sample of one road. This is the number to compare with the
  20 FPS target; the detector latency alone overstates what the system can do.

| backend | image size | test mAP50-95 (vehicle) | test mAP50-95 (4 classes) | detector mean (ms) | p95 (ms) | end-to-end FPS at 960x540 | real time (>= 20 FPS) |
|---|---|---|---|---|---|---|---|
| PyTorch | 640 | 0.624 | 0.449 | 27.8 | 32.8 | 21.6 | yes |
| PyTorch | 480 | 0.581 | 0.437 | 20.2 | 23.9 | 26.7 | yes |
| **ONNX Runtime** | **640** | **0.624** | **0.449** | **14.4** | **16.2** | **33.6** | **yes** |
| ONNX Runtime | 480 | 0.581 | 0.437 | 9.0 | 10.7 | 45.4 | yes |
| OpenVINO FP32 | 640 | 0.624 | 0.449 | 17.8 | 19.2 | 27.6 | yes |
| OpenVINO FP32 | 480 | 0.581 | 0.437 | 12.2 | 13.3 | 33.3 | yes |
| OpenVINO INT8 | 640 | 0.620 | 0.444 | 11.8 | 13.4 | 37.5 | yes |
| OpenVINO INT8 | 480 | 0.578 | 0.433 | 7.9 | 9.6 | 46.2 | yes |
| PyTorch, GPU (reference) | 640 | (same as PyTorch) | | 12.6 | 14.5 | 32.1 | yes |

Time per frame by stage in the end-to-end run (ms):

| backend | detect | track | rules | draw |
|---|---|---|---|---|
| PyTorch 640 | 31.0 | 3.6 | 10.0 | 1.5 |
| ONNX Runtime 640 | 15.3 | 3.4 | 9.6 | 1.4 |
| OpenVINO INT8 640 | 15.6 | 2.7 | 7.2 | 1.1 |
| OpenVINO INT8 480 | 12.0 | 2.4 | 6.2 | 1.0 |

**Choice: ONNX Runtime at 640.** The rule I set was the best accuracy that still runs at
20 FPS or more end to end. Every CPU variant meets the target on this machine; PyTorch,
ONNX Runtime and OpenVINO FP32 at 640 have the same accuracy (the export is exact), and
ONNX Runtime is the fastest of them. INT8 costs 0.003 mAP50-95 and gains 4 FPS; on a
slower CPU it is the one to switch to (one line in `configs/model.yaml`). Dropping to
480 px costs 0.04 mAP50-95, more than any backend change, and is not needed here.
Plain PyTorch only just makes the target (21.6 FPS), so exporting the model matters.

**What the benchmark taught me.** My first end-to-end run reported higher numbers (36.7
FPS for ONNX Runtime at 640) because it timed the first 30 s of the video, when no lanes
are known yet and the wrong-way rule does nothing. Profiling the rules on that video
afterwards showed wrong-way at 8.1 ms per frame and accident at 5.4 ms, most of it spent
recomputing the same track speeds and heights for every rule and testing every track
against every learned lane cell. A per-track cache of those values (cleared when a new
box arrives) and a bounding-box test before each polygon test brought all four rules
from 15.9 to 6.9 ms per frame on a replay of the same tracks (best of three runs of the
old and new code, `$TID_DATA_ROOT/eval/runtime/rule_cost.json`), with identical event
results on both evaluation splits. That replay times the rules alone on the first 750
frames; inside the full pipeline, on the busier stretch after lane learning, they take
9.6 ms per frame (stage table above). The table above is the corrected run, with lanes
learned and the faster rules. After detection, the rules are still the largest cost;
they grow with the number of vehicles (the accident rule compares pairs), so a crowded
junction will be slower than this road.

OpenVINO FP32 was slower than ONNX Runtime on this CPU, alone and in the pipeline,
which I did not expect. The GPU row is only a reference: on this laptop the CPU with
ONNX Runtime matches it end to end, because detection is no longer the bottleneck.

## The service

The service ran on this laptop without Docker (`python -m incident_detection.service`),
with the three cameras in `configs/app.yaml` fed from UA-DETRAC test videos played in a
loop at their real frame rate, and one ONNX Runtime detector shared by the three camera
threads. `/health`, `/metrics`, `/drift`, the dashboard and the API documentation all
answered. In a first run of about ten minutes 24 of the 25 stored alerts got their 10 s clip; the
last one was raised less than 5 s before I stopped the service, so its clip was never
finished.

That first run also showed a bug: the log had the ONNX model loading three times,
although only one detector was built. Ultralytics keeps per-call state in its predictor
and sets it up again when calls overlap, so it is not safe to call from several threads
at once, and the three camera threads were doing exactly that. Calls to the
shared detector are now serialised by a lock (a test checks that two predictions never
overlap). Measured after the fix, over 180 s after about a minute of warm-up
(`$TID_DATA_ROOT/eval/service/throughput.json`, from two scrapes of `/metrics`):

| camera | frames processed | frames dropped | FPS | dropped |
|---|---|---|---|---|
| MVI_40701 | 1,909 | 2,596 | 10.6 | 58 % |
| MVI_40904 | 1,883 | 2,621 | 10.5 | 58 % |
| MVI_40742 | 1,888 | 2,616 | 10.5 | 58 % |

Three cameras share one CPU, so together they get about 32 frames per second, the same
as one camera alone in the benchmark (33.6 FPS); the reader drops what the worker cannot
keep up with. On this machine real time means one camera per process. The rules work in
seconds, not frames, but I have not measured event accuracy at 10 frames per second.

## Drift monitor

Measured on three UA-DETRAC test videos with the deployed detector
(`$TID_DATA_ROOT/eval/drift/validation.json`). The camera baseline is the first 500
frames (20 s); the window is the next 600 frames (24 s), unchanged, darkened (brightness
times 0.3 plus sensor noise, a stand-in for dusk) or blurred (a Gaussian blur, a stand-in
for a dirty or misted lens). PSI above 0.25 flags the camera.

| video | frames | PSI confidence (vs test split) | PSI detections per frame (vs own baseline) | PSI box height (vs own baseline) |
|---|---|---|---|---|
| MVI_40742 | unchanged | 0.235 | 2.27 | 0.09 |
| MVI_40742 | darkened | 0.129 | 8.25 | 0.28 |
| MVI_40742 | blurred | 0.245 | 8.65 | 1.78 |
| MVI_40904 | unchanged | 0.094 | 1.17 | 0.08 |
| MVI_40904 | darkened | 0.130 | 5.59 | 0.95 |
| MVI_40904 | blurred | 0.049 | 8.75 | 5.36 |
| MVI_40701 | unchanged | 0.025 | 2.84 | 0.39 |
| MVI_40701 | darkened | 0.105 | 1.75 | 0.24 |
| MVI_40701 | blurred | 0.038 | 6.74 | 3.45 |

Blur is caught clearly by the vehicle count and the box height. Darkening raises the
box-height PSI on two of the three videos, but not above what one unchanged video shows
(0.28 and 0.95 against 0.39 for unchanged MVI_40701), so no single threshold separates
them. And the unchanged videos are flagged on the vehicle count: over 24 s windows the
number of vehicles in view swings with the traffic lights, so detections per frame
differs between any two short stretches of the same camera. Confidence on its own does
not react to either degradation. What this shows is that the monitor reacts to the
degradations it is meant for, and that with windows this short it cannot tell them from
normal traffic. The deployed settings use a baseline of 9,000 frames and windows of
3,000 frames for that reason (six and two minutes at 25 FPS; about 14 and 5 minutes at
the 10.5 FPS each camera gets with three cameras on this laptop), and I could not measure their false-flag rate: the longest clip I have
is under three minutes. A false flag costs little in this design, because the flag only
decides which frames are offered for labelling (at most one every 2 s per camera), but
it means the flag is not an alarm to show an operator.

## What I would do next

In order of what I expect to help most:

1. **More labelled crashes from fixed cameras.** The first version of the accident
   classifier saw 15 of the 19 crashes it missed, 10 of them with a score of 0.7 or more
   but under the 0.9 threshold; with 34 tuning crashes it cannot separate them from
   junction braking any better. The AI City anomaly videos
   (request form) or long recordings from a few fixed cameras would be the next source,
   and would also allow measuring the drift monitor's false-flag rate.
2. **Tracking through the impact.** In 10 of the 34 tuning crashes and 3 of the held-out
   misses no track follows a crashed vehicle from moving to stopped. Joining tracks lost
   in the impact recovered some; a tracker tuned to keep identities through occlusion
   and sudden stops would do more.
3. **More stopped-vehicle labels for tuning.** The stopped-vehicle settings were
   selected on 2 tuning labels. That is too few to choose three thresholds, and too few
   to tell whether a change helps; the 7 held-out labels cannot be used for it. I have
   not changed those settings since. They need tens of labelled stopped vehicles from
   fixed cameras, from the AI City anomaly track (stalled vehicles are one of its
   anomaly types) or similar footage, before any further tuning means anything.
4. **Stopped vehicles at the head of a queue that formed around them.** The queue-head
   test compares when each vehicle stopped; a vehicle that broke down in a lane where
   others were already slowing is read as waiting. The learned normal-stopping zones are
   the better signal there, once a camera has run long enough to learn them.
5. **Set up the scenes properly.** Road polygons that leave out the far distance and the
   frame edges would remove most of the remaining false alarms on the UA-DETRAC cameras;
   they need an evaluation set with its own held-out cameras to measure the effect
   honestly.
6. **Trucks and motorcycles.** Trucks are the weakest class (test AP50-95 0.228);
   motorcycles are not detected at all, which rules out every crash that involves only
   motorcycles. Both need data rather than tuning.
7. **Several cameras per CPU.** Batch the frames of all cameras through one detector
   call instead of one call per camera thread, then measure event accuracy at the frame
   rate each camera actually gets.
