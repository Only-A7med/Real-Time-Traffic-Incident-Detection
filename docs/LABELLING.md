# Labelling with Label Studio

Two kinds of frames go through Label Studio: frames the service queued while a camera was
drifting (`$TID_DATA_ROOT/labelling_queue`), and my own generalisation set
(`$TID_DATA_ROOT/generalisation/queue`, 300 frames sampled evenly from 60 CADP preview
clips, footage the detector never saw in training). Both come with the current model's
boxes as pre-annotations, so labelling means correcting boxes rather than drawing them.

## 1. Start Label Studio with access to the data folder

Label Studio reads the images from disk, so it is started with local file serving
enabled and the data root as document root:

```bash
pip install label-studio
export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$TID_DATA_ROOT"
label-studio start
```

(On Windows use `set` instead of `export`.)

## 2. Create the project and import the tasks

Create the tasks file for a queue (already done for the generalisation set):

```bash
python -m incident_detection.retraining.labelstudio export \
    --queue "$TID_DATA_ROOT/generalisation/queue" --out "$TID_DATA_ROOT/generalisation/tasks.json"
```

In Label Studio: create a project, paste `label_config.xml` (written next to
`tasks.json`) under *Settings, Labeling Interface, Code*, add a *Local files* source
storage pointing at the queue folder (no sync needed: the tasks refer to the files), and
import `tasks.json`.

Label every car, bus, van and truck (UA-DETRAC's "others" are trucks here). Delete boxes
on anything else, including motorcycles. Skip title cards and frames with no road.

## 3. Export and convert

Export the project as *JSON*, then convert it into a YOLO dataset. Frames are split by
source video into training and test parts:

```bash
python -m incident_detection.retraining.labelstudio import \
    --export project-export.json --out "$TID_DATA_ROOT/datasets/generalisation"
```

## 4. Use the labels

Score the deployed detector on the generalisation set:

```bash
python -m incident_detection.retraining.generalisation evaluate \
    --labels "$TID_DATA_ROOT/datasets/generalisation"
```

Or retrain on queued drift frames and promote only if the new model is better on both
the UA-DETRAC test split and the new frames:

```bash
python -m incident_detection.retraining.retrain --new-data "$TID_DATA_ROOT/datasets/new_labels"
```
