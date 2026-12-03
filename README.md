# Real-Time Traffic Incident Detection

A computer vision system that watches fixed road camera video and raises alerts for four
incident types: stopped vehicle, accident, wrong-way driving and congestion. It combines a
vehicle detector fine-tuned on UA-DETRAC, multi-object tracking, rule-based event logic, a
service with a live dashboard, and monitoring with a retraining loop. The design target is
real-time throughput on an ordinary CPU rather than on a dedicated graphics card.

Work in progress.

## Documentation

- [Data](docs/DATA.md): sources, licences, class mapping and splits
- [Results](docs/RESULTS.md): detector accuracy on the UA-DETRAC test set, latency and
  error analysis

## Licence

MIT, see [LICENSE](LICENSE).
