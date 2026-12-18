# Social Context Recognition for Robotics Navigation

CS470 research project at Sonoma State University. The system analyzes RGB video to identify the scene, group nearby people using their positions and body orientations, and recognize activities that can inform navigation decisions.

## Pipeline

| Stage | Method |
| --- | --- |
| Scene recognition | Fine-tuned ResNet-18 classifies frames into eight scene categories. |
| Grouping | YOLO detects people and ground surfaces. Depth Anything 3 and a RANSAC ground-plane fit estimate positions, and JointBDOE estimates body orientation. Proximity and orientation identify groups. |
| Activity recognition | A frozen DINOv3 ViT-S/16 backbone and a trained multi-label head score each group crop for conversation, walking, standing, sitting, studying, and queueing. |
| Integration | Scene, group, and activity predictions provide context for navigation decisions, such as going around a group or a queue. |

## Run the pipeline

Use the [setup and run instructions](pipeline/README.md) to process the bundled
example video or your own video. The pipeline writes an annotated video and
per-frame predictions for the scene, detected groups, and group activities.

## Results reported in the paper

- Scene recognition achieved 86% accuracy.
- Activity recognition achieved 0.67 macro F1.
- The team evaluated grouping qualitatively on test videos.

## Authors

Andrew Garabolio, Ei Ei Khaing, Owen Draves, Brandon Daubs, and Gurman Gill.
