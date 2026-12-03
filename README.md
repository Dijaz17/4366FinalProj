# Detecting Workers and Safety Gear in Offshore Rig CCTV Footage

**CSCI 4/6366 Deep Learning, Final Project** · Professor Joel Klein · Danial Ijaz

## Project Summary

This project trains a convolutional neural network to draw bounding boxes around workers in CCTV footage from offshore oil rigs and to identify whether they are wearing required safety gear such as helmets and high visibility vests. It follows the Bounding Box example project from the course, applied to a real industrial setting.

The project is a focused piece of SentryRig, my senior design capstone. SentryRig is an AI system that monitors rig CCTV cameras and flags safety violations while running fully offline, and I am the team member responsible for its AI model. For this course I am developing and evaluating the object detector on its own.

## Team

| Name | GitHub Username | Role |
|---|---|---|
| Danial Ijaz | `Dijaz17` | Sole team member |

## Datasets

| Dataset | Original Source | How It Is Used |
|---|---|---|
| Ultralytics Construction-PPE | https://docs.ultralytics.com/datasets/detect/construction-ppe/ | Fine tuning and validation for the person and safety gear classes (the `forklift` class is dropped, leaving 11 classes) |
| COCO | https://cocodataset.org | Used only through the pretrained YOLOv8s weights the model starts from |
| SentryRig rig footage | Collected and labeled by Team Cubed in CVAT and Labelbox (not publicly hosted) | Testing on realistic rig camera views |

Image data is not committed to this repository. Construction-PPE is downloaded automatically by Ultralytics from its `construction-ppe.yaml` config, and the `data/` folder holds any local dataset configs and sample frames.

## Approach

1. **Baseline model.** I start from YOLOv8s pretrained on COCO, the same model size used in the SentryRig alpha, and fine tune it on the safety gear data in Google Colab.
2. **Tiled inference.** Rig cameras are mounted high and cover wide decks, so distant workers and their helmets take up very few pixels. At the default `imgsz=640`, a 1920 x 1080 frame is shrunk to about a third of its width before the model sees it, which can erase a small worker almost entirely. To keep that detail I use the `tile` argument built into Ultralytics, which splits each frame into overlapping windows at the model's input size, runs the detector on every window, and merges the boxes back onto the full frame.
3. **Comparison.** I compare three settings on the same footage, full frame inference, tiled inference, and full frame inference at a larger `imgsz`. For each one I report precision, recall, mAP50, mAP50-95, and frames per second.

## Why Ultralytics Tiling Instead of the SAHI Library

My original proposal planned to use the SAHI library from Akyon and colleagues. I am now using the tiling built into Ultralytics instead, for four reasons.

- It needs no extra package, which keeps the offline SentryRig deployment simpler.
- Ultralytics now treats `tile` as the replacement for its older SAHI integration, and it is built on the same slicing idea from the SAHI paper.
- It works for training, validation, prediction, and tracking, so it will carry over when SentryRig adds ByteTrack tracking in its next model iteration.
- Validation merges the tiled predictions before scoring them against the original annotations, so tiled and untiled results can be compared directly.

## Initial Work

The first commit contains this README and two notebooks.

- `notebooks/SentryRig_training.ipynb` is the Google Colab run that builds the 11 class Construction-PPE subset and fine tunes YOLOv8s on it at `imgsz=640`.
- `notebooks/01_baseline_and_tiling.ipynb` is the starter notebook for the tiling comparison. It installs Ultralytics and loads the pretrained YOLOv8s model, and has placeholder sections for running baseline detection on sample rig frames and then the same frames with `tile=640` so the two sets of detections can be compared side by side.

## Current Repository Structure

```
.
├── README.md
├── notebooks/
│   ├── 01_baseline_and_tiling.ipynb   # baseline vs tiled inference (starter)
├── weights/       # pretrained yolov8s.pt
├── data/          # dataset configs and sample frames (images are not committed)
└── results/       # metrics, plots, and example detections
```

## References

- Ultralytics. *Construction-PPE Dataset.* https://docs.ultralytics.com/datasets/detect/construction-ppe/
- Ultralytics. *High Resolution Tiling* guide. https://docs.ultralytics.com/guides/high-resolution-tiling
- Ultralytics. *Ultralytics YOLO* repository. https://github.com/ultralytics/ultralytics
- Akyon, F. C., Altinuc, S. O., and Temizel, A. (2022). *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection.* IEEE ICIP. https://arxiv.org/abs/2202.06934
- Nath, N. D., Behzadan, A. H., and Paal, S. G. (2020). *Deep learning for site safety, real time detection of personal protective equipment.* Automation in Construction, 112. https://doi.org/10.1016/j.autcon.2020.103085
