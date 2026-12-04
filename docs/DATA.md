# Data

All datasets live outside the repository under `$TID_DATA_ROOT` (default
`~/traffic-data`). Nothing in this document is redistributed by this project; each
dataset must be obtained from its source under its own terms.

| Dataset | Used for | Source | Licence / terms | Commercial use |
|---|---|---|---|---|
| UA-DETRAC (frames) | detector training and evaluation, tracking evaluation, stitched test videos | Zenodo record [14030107](https://zenodo.org/records/14030107), file `UA-DETRAC.zip` | Zenodo record: CC BY 4.0 (applies to the repackaged bundle); original dataset: no licence stated, see below | unclear, treat as research only |
| UA-DETRAC (XML annotations) | labels, ignore regions, weather and camera attributes | authors' project page, [DETRAC-Annos](https://sites.google.com/view/daweidu/projects/ua-detrac) Google Drive folder | no licence stated; the page asks users to cite the paper | unclear, treat as research only |
| CADP | accident event evaluation (fixed CCTV views) | [project page](https://ankitshah009.github.io/accident-forecasting-traffic-camera/) and the authors' Google Drive folder linked from its release README | "non-commercial and research-based purposes, and prior permission is required from the authors for any other use" | **no** |
| AI City Challenge anomaly track | optional | [request form](https://docs.google.com/forms/d/e/1FAIpQLSdOVC33d-R23PCuBdSsmo08e-98HiDLykhIIAzryjzjYoilVQ/viewform) | per the challenge's data agreement | not checked |

## UA-DETRAC

UA-DETRAC (Wen et al., *UA-DETRAC: A New Benchmark and Protocol for Multi-Object
Detection and Tracking*, CVIU 2020) is 100 sequences (about 140,000 frames, 960x540,
25 fps) recorded at road-side and overpass cameras in Beijing and Tianjin, with box and
track annotations for cars, buses, vans and other vehicles.

**Licence situation.** The original University at Albany download pages no longer serve
files. The authors' current project page links the images and annotations on Google
Drive and states no licence, only a request to cite the paper. The frames used here come
from a third-party Zenodo bundle released under CC BY 4.0; that licence covers the
bundle as published, not the underlying recordings, whose terms were never stated. The
dataset is widely used in academic work; I use it for research and portfolio purposes
only and do not redistribute frames or labels.

**Frames.** `UA-DETRAC.zip` from Zenodo, 9,903,928,933 bytes, MD5
`7c95672c6de412888df774b7a3d1e11f` (published on the record and verified after
download). It holds `images/` and YOLO `labels/` in `train` (the 60 official training
sequences) and `val` (the 40 official test sequences). File names keep the sequence and
frame number (`MVI_20011__img00001.jpg`). Its YOLO labels are not used: they lack the
ignore regions and the weather attributes.

**Annotations.** `DETRAC-Train-Annotations-XML.zip` (60 sequences) and
`DETRAC-Test-Annotations-XML.zip` (40 sequences) from the authors' Drive folder. Each XML
file holds per-frame boxes with a vehicle type and track ID, the sequence's ignore
regions, its weather (`sunny`, `cloudy`, `rainy`, `night`) and camera state. Both zip
files pass a CRC test of every member.

### Conversion

- **Classes:** `car`→`car`, `bus`→`bus`, `van`→`van`, `others`→`truck`. The "others"
  class is mostly lorries and pick-ups, so it is folded into `truck` rather than dropped.
- **Ignore regions:** filled with grey (114, the letterbox colour the detector already
  treats as padding) in every image, so vehicles inside them, which are not labelled,
  are neither seen nor counted as false positives. Some sequences do label the distant
  vehicles inside their ignore regions; a labelled box more than 50 percent inside an
  ignore region is dropped, since the model can no longer see it. This matches the
  official UA-DETRAC protocol, which excludes ignore regions from evaluation.
- **Frames:** only frames that appear in the XML are used (a frame missing from the XML
  is unannotated, not necessarily empty), then every 10th of them is kept: consecutive
  frames at 25 fps are near-duplicates, and the subsample keeps training time sensible.
- **Splits, by sequence:** the 40 official test sequences are the test split; the 60
  official training sequences are divided into train and validation (about 5:1),
  stratified by weather so each condition appears in every split. The split is
  committed in `configs/splits/detrac.yaml`, and no sequence appears in two splits.

Build: `python -m incident_detection.data.build` (reads the zip directly, no
extraction). Statistics: `python -m incident_detection.data.stats`, which writes [figures/dataset_stats.md](figures/dataset_stats.md).

## CADP

The Car Accident Detection and Prediction dataset (Shah et al., 2018) is 1,416 accident
segments from YouTube traffic camera videos, 205 with full spatio-temporal annotations.
The original videos are on YouTube only; the authors' Drive folder holds a list of video
IDs, low-resolution preview clips (20 fps) and extracted frames. I use only what the
authors publish themselves, never downloads from YouTube, and only for evaluating the
accident rule. Its terms are non-commercial research use.

## Event evaluation set

No public dataset has fixed-camera footage labelled with all four event types, so I built
a set from what is available: `data/events/videos.csv` lists the videos and
`data/events/annotations.csv` the labelled events. The videos are split by source video
before any rule is run on them, 43 for tuning and selecting thresholds and 52 held out for
the reported numbers; two shots cut from the same CADP video, and two news edits of one
crash, always share a split.

### What counts as one incident

A crash is rarely one vehicle. The cars that hit each other stop, and then the traffic
behind them stops too. My first labels marked the crash only, so every alert about a car
queued behind it was counted as a false alarm, and every alert about the crash itself was
credited whichever car it was about. The labels now follow one definition: **an incident
is the vehicle or vehicles that cause it, plus the vehicles that stopped because of it.**
Each label therefore has two areas, both as boxes in the clip's pixels at the moment the
causing vehicles come to rest:

- `box` covers the causing vehicles. An alert matches the label only if it is about a
  vehicle overlapping this box (grown by 25 percent, since the vehicles still shift a
  little after the reference frame).
- `region` also covers the vehicles stopped because of the incident. An alert about one
  of them inside the label's time window is neither a detection nor a false alarm: those
  vehicles really are stopped, and the incident they belong to is already labelled.

The boxes were made from the cached tracks: for each incident I noted the ids of the
causing (and the stopped) vehicles on a contact sheet with the tracker's ids drawn on,
and the box is the union of those tracks' boxes at the reference time. Where the tracker
never followed a vehicle, I drew the box by hand in pixels.

Other rules applied while labelling:

- a shot that starts with the crash already over (vehicles at rest, impact not visible)
  is labelled stopped vehicle, not accident: no rule could see the impact;
- crashes that involve only motorcycles, bicycles or pedestrians are left out, because
  the detector has no class for them; shots from moving or dashboard cameras, zoomed
  replays and shots whose crash cannot be made out at 360 px were dropped (18 clips);
- an accident alert counts for a stopped-vehicle label (the vehicle is stopped and the
  alert is about it), but a stopped-vehicle alert does not count for an accident.

| type | tuning | held-out | source |
|---|---|---|---|
| accident | 34 | 32 | CADP preview clips, one camera shot around the crash (`evaluation.shots` finds the cuts); impact time by eye |
| stopped vehicle | 2 | 7 | CADP shots that start after the crash; UA-DETRAC from the annotated tracks, checked by eye (a car stopped at the lane edge, a police tow truck parked twice) |
| wrong-way driving | 2 | 4 | synthetic: UA-DETRAC test videos that play backwards for their last 12 s (`evaluation.event_clips`) |
| congestion | 2 | 2 | UA-DETRAC test sequences, from the annotated tracks with the rule's definition |

The held-out part keeps videos with no incident on purpose: 10 UA-DETRAC junction and
road videos with no crash or stopped vehicle, and 3 CADP shots of busy junctions with no
incident in view. Without them, a false alarm rate would only measure crash scenes.

The labels before this revision (27 events) were re-scored with the same definition: the
accident and stopped-vehicle labels that described one crash twice became one accident
label, and every label got its box and region. 62 new labels come from the CADP clips
added in this revision.

UA-DETRAC sequences with neighbouring numbers come from the same camera site, and the
split is by sequence, so some held-out UA-DETRAC cameras also appear in the tuning part
and among the classifier's negatives below (see RESULTS.md); the CADP part is split by
source video and has no such overlap.

### Negatives for the accident classifier

`data/events/negatives.csv` lists 19 UA-DETRAC test sequences that no other part of the
project uses. They are junction and road scenes with red-light queues, buses and turning
traffic, and no crash. They are only used as negatives when training the accident
classifier and in its cross-validation, never in the reported evaluation.
`evaluation.accident_model` builds their videos from the frames into
`$TID_DATA_ROOT/videos/negatives`.

## AI City Challenge anomaly track

Access needs a request form, so it is not used: `$TID_DATA_ROOT/raw/aicity` does not
exist on my machine. Its anomaly videos (stalled vehicles and crashes on highways) would
be the natural next source of incident labels from fixed cameras.
