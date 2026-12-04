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
a small set from what is available: `data/events/videos.csv` lists the videos and
`data/events/annotations.csv` the labelled events (video, type, start and end in seconds
from the start of the clip). The videos are split before any rule was run on them:
13 for tuning thresholds and 18 held out for the reported numbers.

| type | labelled events | source | how the labels were made |
|---|---|---|---|
| accident | 10 | CADP preview clips, one camera shot around the crash (`evaluation.shots` finds the cuts) | impact time by eye from timestamped contact sheets and frame stepping; the event lasts until the clip ends |
| stopped vehicle | 7 | 4 CADP clips (crashed vehicle at rest), 3 UA-DETRAC sequences | CADP by eye; UA-DETRAC from the annotated tracks with the rule's definition, then checked by eye (a car stopped at the lane edge, a police tow truck parked twice) |
| wrong-way driving | 6 | synthetic: UA-DETRAC test videos that play backwards for their last 12 s (`evaluation.event_clips`) | the reversal time; reported separately because the footage is synthetic |
| congestion | 4 | UA-DETRAC test sequences | the annotated tracks with the rule's definition (at least 8 vehicles, mean speed under 0.3 heights per second, for 15 s) |

27 events, short of the 30 I aimed for. CADP's preview clips are edited news footage:
many are duplicates of the same crash (three IDs show one video), and most contain cuts,
zooms and replays. Only single-camera shots with a visible impact were kept; snow
pile-ups where the impact cannot be placed in time were left out. Labels made from
annotated tracks share the rule's definition, so they test the detector and tracker
feeding the rule more than the definition itself; the accident and stopped-vehicle
labels made by eye do not have that bias.

## AI City Challenge anomaly track

Access needs a request form, so it is not used. It is optional for this project.
