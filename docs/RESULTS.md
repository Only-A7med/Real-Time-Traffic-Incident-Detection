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

31 videos with 27 labelled events (the full list and how each was labelled are in
[DATA.md](DATA.md#event-evaluation-set) and `data/events/`):

| event | labelled | source |
|---|---|---|
| accident | 10 | CADP crash clips; impact time labelled by eye from contact sheets |
| stopped vehicle | 7 | 4 crashed vehicles at rest in CADP clips, labelled by eye; 3 on UA-DETRAC from the annotated tracks, checked by eye |
| wrong way | 6 | synthetic: UA-DETRAC videos that play backwards from a set time, so all traffic reverses at once; much easier than one wrong-way car among normal traffic, so recall here is an upper bound |
| congestion | 4 | UA-DETRAC, from the annotated tracks and the rule's definition |

So 14 of the 27 labels were made by eye on CADP footage, and the 6 wrong-way events are
synthetic. Before any rule was run, the videos were split into a tuning part (13 videos,
10.4 minutes) and a held-out part (18 videos, 15.4 minutes). A prediction counts as
correct if its alert is raised between 3 s before the labelled start and 3 s after the
labelled end; further predictions for the same label count as duplicates, not false
alarms. The delay is from the labelled start to the alert, so it includes each rule's
built-in waiting time (10 s for a stopped vehicle, 15 s for congestion).

My first version of this evaluation placed each prediction at the moment its condition
began rather than when the alert was raised, which hid the debounce: congestion looked
15 s faster than it is. I found this when the demo video showed no congestion alert where
the evaluation said there was one. With the fix, the detected and missed counts did not
change on either split; only the delays did. The thresholds were tuned with the first
version and were not tuned again.

### Thresholds

Each rule was tuned by a grid search on the tuning videos only (best F1; between equals,
the setting closest to the starting values). Values that changed from the starting ones,
all in `configs/events.yaml`:

| rule | parameter | starting value | tuned value |
|---|---|---|---|
| stopped vehicle | maximum speed (heights per second) | 0.1 | 0.05 |
| wrong way | maximum cosine to the lane direction | -0.5 | -0.7 |
| wrong way | minimum duration (s) | 2.0 | 3.0 |
| accident | collision IoU | 0.1 | 0.05 |
| accident | minimum box height (fraction of frame height) | 0 | 0.08 |
| accident | moving window before braking (s) | 0.5 | 1.0 |
| accident | queue radius (box heights) | 5 | 12 |
| congestion | (unchanged: mean speed 0.3, 15 s) | | |

The accident rule changed during tuning, not only its thresholds. The best F1 of the
first version on the tuning videos was 0.037: it raised alerts at almost every junction,
vehicles braking hard into a red-light queue and standing still pass every test of that
version, and queued cars overlap in perspective. I added the queue check, the minimum
box height and the longer moving window (see [DESIGN.md](DESIGN.md#event-rules)), and
tuned the new parameters on the tuning videos in three grid passes. Accident F1 on the
tuning videos went from 0.037 to 0.40 (the grid logs of every pass are
`$TID_DATA_ROOT/logs/tune*.log`).

### Results

The labels have a time but no position, so "detected" means an alert of the right type
was raised in the label's time window, whichever vehicle it was about. CADP labels run
to the end of the clip, so that window can be up to 50 s long. I therefore looked at
every matched alert on the frame where it was raised and recorded whether its box is on
the vehicle the label is about (`data/events/credit_checks.csv`); congestion covers the
whole road, so there is nothing to localise. Precision and recall below use the time
match; the eye-checked column is the stricter measure.

Tuning videos (13 videos, 0.173 h), the data the thresholds were chosen on:

| event | labelled | detected | on the right vehicle (checked by eye) | missed | false alarms | precision | recall | false alarms per hour | median delay (s) |
|---|---|---|---|---|---|---|---|---|---|
| stopped vehicle | 3 | 2 | 2 | 1 | 1 | 0.67 | 0.67 | 5.8 | 10.8 |
| accident | 4 | 3 | 1 | 1 | 8 | 0.27 | 0.75 | 46.2 | 3.4 |
| wrong way | 2 | 2 | 1 | 0 | 1 | 0.67 | 1.00 | 5.8 | 5.5 |
| congestion | 2 | 2 | 2 | 0 | 1 | 0.67 | 1.00 | 5.8 | 28.4 |

**Held-out videos** (18 videos, 0.257 h) with the final thresholds. They were scored once
before the measurement fix described above and once after it, with identical counts:

| event | labelled | detected | on the right vehicle (checked by eye) | missed | false alarms | precision | recall | false alarms per hour | median delay (s) |
|---|---|---|---|---|---|---|---|---|---|
| stopped vehicle | 4 | 2 | **0** | 2 | 20 | 0.09 | 0.50 | 77.8 | 5.9 |
| accident | 6 | 1 | **0** | 5 | 45 | 0.02 | 0.17 | 175.0 | 39.8 |
| wrong way | 4 | 3 | 3 | 1 | 18 | 0.14 | 0.75 | 70.0 | 3.1 |
| congestion | 2 | 1 | 1 | 1 | 2 | 0.33 | 0.50 | 7.8 | 41.9 |

On the held-out videos none of the stopped-vehicle and accident credits survives the
check: one stopped-vehicle alert is on an object at the frame edge and was raised before
the crash, one on the car queued behind the crashed car, and the accident alert is on a
reflection in flood water. So held-out recall for those two types is effectively zero.
The stopped-vehicle delay of 5.9 s, shorter than the rule's own 10 s, is the same
mismatch: those alerts are about vehicles that stood still before the labelled one did.
On the tuning videos two of the three accident credits are on uninvolved vehicles (a
distant bus, a red pickup), and one wrong-way credit could not be confirmed on the frame.

For comparison only (not used to choose anything), the held-out videos with every
threshold at its starting value (for the accident rule: queue check within 5 box heights,
no size filter, 0.5 s moving window); these are time matches, not checked by eye:

| event | detected | false alarms |
|---|---|---|
| stopped vehicle | 2 of 4 | 21 |
| accident | 4 of 6 | 131 |
| wrong way | 3 of 4 | 10 |
| congestion | 1 of 2 | 2 |

The tuned rules do not hold up on the held-out videos. With 2 to 6 labels per type the
recall figures are coarse (one event moves recall by 17 to 50 points). The false alarm
rates, 70 to 175 per hour for three of the four types, are far from usable, though they
come from 15 minutes of video and are concentrated in a few scenes: 12 of the 18
wrong-way false alarms are on one junction video, and 11 of the 20 stopped-vehicle ones
are real cars queued behind a crash, which a different labelling policy would count as
correct. Tuning cut accident false alarms from 131 to 45 on the
held-out videos, but also lost three of the four time matches the starting values had.
The thresholds were fitted to 13 videos and do not transfer; the honest summary is that
wrong-way and congestion detection work where the scene is simple, and accident
detection by hand-set rules does not work on this data.

### False alarms and misses

Every held-out error was looked at on a frame from the video. Where the cause is a rule
condition, it was checked by switching that condition off, without changing the
thresholds; the other causes (a motorcycle, night glare, the measured mean speed) come
from the frames and the track data.

Misses (9 by time; with the eye check, the 2 stopped-vehicle and 1 accident time
matches described above are misses too, 12 in all):

| video | event | cause |
|---|---|---|
| cadp_YtKuNIcpvlY | accident | the traffic behind the crash stops too, so the queue check reads the stop as a queue |
| cadp_5dwPSzpV9pw | accident | pile-up: all the vehicles involved stop together (queue check) and are small in the 360 px frame (size filter) |
| cadp_MxiC2UdOzE8 | accident | removed by the queue check and the size filter together; the starting values find it |
| cadp_T2PeqBcJn3E | accident | night glare and a vehicle flipping out of the frame break the tracks; missed with any thresholds |
| cadp_QIeJH4MckAA | accident | a car hits a motorcycle, and motorcycles are not a detector class |
| MVI_39361_rev | wrong way | lane learning kept one cell: in the first 30 s the junction queue hardly moved, so few cells had consistent headings |
| MVI_40904 | stopped vehicle | a parked tow truck next to parked and queued cars is suppressed as a queue (with the suppression off it is found, at the cost of 24 false alarms) |
| MVI_40905 | stopped vehicle | the same tow truck, the same cause |
| MVI_40904 | congestion | the mean speed in the region stayed at 0.35 to 0.48 heights per second, above the 0.3 threshold, for most of the labelled period |

False alarms (85):

| event | count | cause |
|---|---|---|
| accident | 45 | 44 at UA-DETRAC junctions: buses occluding cars and boxes overlapping in perspective while traffic brakes for a red light; 1 at a CADP crash scene before the labelled pile-up |
| stopped vehicle | 20 | 11 are cars that really are stopped in the queue behind a CADP crash (the label is the crash, not each car); 5 in one night clip (cadp_Ac4k5qc-fr0): reflections in flood water detected as vehicles, and among them the crashed car, which has no stopped-vehicle label; 2 a car waiting at a turn lane; 2 a bus at a far bus stop and a van at a traffic island |
| wrong way | 18 | 16 are small, distant vehicles turning at junctions through cells learned from one direction (12 on MVI_40892 alone); 2 on the far carriageway at the top edge of MVI_40742 |
| congestion | 2 | long red-light queues at junctions that meet the definition but were not labelled as congestion |

Two patterns cover most of it. Junctions break the assumptions of all three motion rules
(queues look like stops and crashes, turns look like wrong-way driving), and the
UA-DETRAC cameras look at junctions. Distant vehicles are a few pixels tall, so their
speed and heading are mostly noise. The scene file can exclude both (a tighter road
polygon, stop-allowed zones at stop lines), which is how a real camera would be set up,
but I did not do it for the held-out scenes because that would have meant tuning on them.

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

1. **Set up the scenes properly.** Most false alarms come from junction boxes and from
   vehicles a few pixels tall. Per-camera stop-allowed zones at stop lines and a road
   polygon that leaves out the junction and the far distance are what a real deployment
   would have, and they need no new code; they need an evaluation set with its own
   held-out cameras to measure the effect honestly.
2. **More and better event labels.** 27 events are too few to tune the rules' thresholds reliably. Long
   continuous recordings from a few fixed cameras, labelled for every stop, queue and
   crash, would also allow measuring the drift monitor's false-flag rate.
3. **Learn the accident decision.** Replace the hand-set triggers with a small classifier
   over track features (speed and heading histories of nearby vehicles), trained on
   crash footage; the confirmation-by-standstill idea can stay as a feature.
4. **Trucks and motorcycles.** Trucks are the weakest class (test AP50-95 0.228);
   motorcycles are not detected at all, which cost one held-out crash. Both need data
   rather than tuning.
5. **Several cameras per CPU.** Batch the frames of all cameras through one detector
   call instead of one call per camera thread, then measure event accuracy at the frame
   rate each camera actually gets.

