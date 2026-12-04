# Results

Measured results of the vehicle detector. Every number here comes from a saved metrics
file (`$TID_DATA_ROOT/eval/<run>/metrics_test.json`), a training run's `results.csv`
or a latency file, through `python -m incident_detection.evaluation.report`. All runs
are also logged to MLflow.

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

The first three fine-tuned runs used a batch from AutoBatch at 70 percent of GPU memory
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
**These are detector-only figures:** the 33 frames per second of the nano model is the
detector alone, not the whole pipeline. End-to-end throughput (reading, detection,
tracking, rules and drawing) for every runtime variant is in the runtime section below.
The latency was measured for `ft_yolo26n_e30`; the improvement runs have the same
architecture and size, so the same cost.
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
  the same (0.624 against 0.621).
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
