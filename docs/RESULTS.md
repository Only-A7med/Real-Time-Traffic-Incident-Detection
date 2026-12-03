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
  epoch 14, best epoch 4. Kept for comparison.
- `ft_yolo26n_e30`: **the nano model I report**, 30 epochs without early stopping,
  weights from the epoch with the best validation mAP50-95 (epoch 7). Chosen over
  `ft_yolo26n` by validation mAP50-95 (0.624 against 0.599), not by test score.
- `ft_yolo26n_e30_last`: the same run's final epoch, shown only to make a point about
  model selection (below).
- `ft_yolo26s`: small model, 50 epochs with patience 10; stopped at epoch 22, best
  epoch 12.

All fine-tuned runs: image size 640, batch from AutoBatch at 70 percent of GPU memory,
optimizer chosen by Ultralytics (AdamW), standard Ultralytics augmentation, seed 0.

### Overall (test split)

| model | mAP50 | mAP50-95 | precision | recall | class-agnostic mAP50-95 | Ultralytics val mAP50-95 (multi-label) |
|---|---|---|---|---|---|---|
| zero_shot_yolo26n | 0.499 | 0.347 | 0.775 | 0.494 | 0.562 | n/a |
| ft_yolo26n | 0.605 | 0.414 | 0.645 | 0.627 | 0.606 | 0.447 |
| ft_yolo26n_e30 | 0.590 | 0.401 | 0.678 | 0.555 | 0.597 | 0.422 |
| ft_yolo26n_e30_last | 0.604 | 0.418 | 0.714 | 0.583 | 0.615 | n/a |
| ft_yolo26s | 0.659 | 0.466 | 0.789 | 0.617 | 0.637 | 0.494 |

### Car, bus and truck only

| model | mAP50-95, 4 classes | mean AP50-95 car/bus/truck | car/bus/truck, vans ignored: mAP50 | mAP50-95 |
|---|---|---|---|---|
| zero_shot_yolo26n | 0.347 | 0.462 | 0.698 | 0.485 |
| ft_yolo26n | 0.414 | 0.435 | 0.656 | 0.441 |
| ft_yolo26n_e30 | 0.401 | 0.404 | 0.618 | 0.410 |
| ft_yolo26n_e30_last | 0.418 | 0.425 | 0.640 | 0.432 |
| ft_yolo26s | 0.466 | 0.475 | 0.692 | 0.478 |

### Per class

| model | car AP50 | car AP50-95 | bus AP50 | bus AP50-95 | van AP50 | van AP50-95 | truck AP50 | truck AP50-95 |
|---|---|---|---|---|---|---|---|---|
| zero_shot_yolo26n | 0.816 | 0.549 | 0.741 | 0.493 | 0.000 | 0.000 | 0.440 | 0.344 |
| ft_yolo26n | 0.864 | 0.595 | 0.815 | 0.533 | 0.479 | 0.350 | 0.262 | 0.178 |
| ft_yolo26n_e30 | 0.858 | 0.589 | 0.818 | 0.525 | 0.528 | 0.393 | 0.154 | 0.098 |
| ft_yolo26n_e30_last | 0.862 | 0.606 | 0.843 | 0.567 | 0.530 | 0.397 | 0.183 | 0.101 |
| ft_yolo26s | 0.884 | 0.636 | 0.861 | 0.573 | 0.573 | 0.438 | 0.317 | 0.216 |
| test boxes | 51596 |  | 6548 |  | 3549 |  | 1630 | |

### mAP50-95 per condition

| model | sunny | cloudy | rainy | night |
|---|---|---|---|---|
| zero_shot_yolo26n | 0.370 | 0.326 | 0.340 | 0.321 |
| ft_yolo26n | 0.634 | 0.475 | 0.380 | 0.366 |
| ft_yolo26n_e30 | 0.638 | 0.456 | 0.354 | 0.363 |
| ft_yolo26n_e30_last | 0.625 | 0.434 | 0.386 | 0.381 |
| ft_yolo26s | 0.654 | 0.506 | 0.417 | 0.440 |

### mAP50-95 per condition, car/bus/truck with vans ignored

| model | sunny | cloudy | rainy | night |
|---|---|---|---|---|
| zero_shot_yolo26n | 0.563 | 0.456 | 0.490 | 0.434 |
| ft_yolo26n | 0.684 | 0.497 | 0.403 | 0.450 |
| ft_yolo26n_e30 | 0.677 | 0.457 | 0.362 | 0.421 |
| ft_yolo26n_e30_last | 0.709 | 0.437 | 0.396 | 0.448 |
| ft_yolo26s | 0.696 | 0.504 | 0.439 | 0.479 |

### Training

| run | epochs run | best epoch | val mAP50 | val mAP50-95 | training time (h) | GPU |
|---|---|---|---|---|---|---|
| ft_yolo26n | 14 | 4 | 0.783 | 0.599 | 0.785 | NVIDIA RTX A500 Laptop GPU |
| ft_yolo26n_e30 | 30 | 7 | 0.788 | 0.624 | 1.568 | NVIDIA RTX A500 Laptop GPU |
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
Training times are not strictly comparable: `ft_yolo26n` used 6 dataloader workers,
the others 4.

## What the numbers say

- **Fine-tuning helps the four-class task:** the small model reaches mAP50-95 0.466
  and the nano 0.401 to 0.418, against 0.347 for the COCO model, which cannot find
  vans at all.
- **On car, bus and truck alone, fine-tuning did not beat COCO.** With vans ignored,
  the zero-shot nano scores 0.485; the fine-tuned nano runs 0.410 to 0.441, and the
  small model 0.478. Fine-tuning improves car and bus, but truck falls from 0.344 to
  between 0.10 and 0.22, and rainy scenes fall from 0.490 to between 0.36 and 0.44.
  The training split has 323 truck boxes and 8 rainy sequences; COCO has many more of
  both.
- **The longer nano schedule did not help.** Validation mAP50-95 peaked at epoch 7 and
  then drifted down to 0.537 by epoch 30, including after the learning rate had
  decayed and mosaic was switched off. The training loss kept falling. With 50
  training sequences the model fits those scenes, so more epochs are not the lever;
  more varied data is.
- **Validation is a weak judge here.** The 10 validation sequences hold only 35 truck
  boxes, and truck is a quarter of the mean. The epoch picked by validation (7) scores
  0.401 on test, the last epoch 0.418. I still select by validation, since choosing by
  test score would make the test numbers optimistic, but differences under about 0.02
  between runs should not be read as real.
- **Small against nano:** +0.048 to +0.065 mAP50-95 for 2.3 times the CPU time. Nano
  runs at 33 frames per second on this CPU with plain PyTorch, before any export or
  quantisation; small at 14.5.

## Trucks are under-represented

Truck is the weakest class in every fine-tuned model (AP50-95 0.10 to 0.22, against 0.34
for the COCO model). The training split has 323 truck boxes out of 48,386 (0.7
percent), the validation split 35, while the test split has 1,630. Ways to fix it, in
the order I would try them:

1. **Sample truck frames more densely.** Frames are taken every 10th; for sequences
   with trucks, every frame (or every 2nd) can be added from data already on disk,
   with repeat-factor sampling so images with rare classes are seen more often.
2. **Rebalance validation.** Move one or two truck-rich training sequences into
   validation so model selection is not decided by 35 boxes.
3. **Add truck images from another source** with a compatible licence, or keep the
   COCO model's truck knowledge by fine-tuning with a lower learning rate or frozen
   early layers.
4. **Merge classes if the use allows it.** The incident rules downstream do not depend
   on class, and the class-agnostic score (0.597 to 0.637) is what they rely on.

## Error analysis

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
