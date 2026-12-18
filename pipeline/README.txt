Social-context video application

Run the default social-context command:

    python main.py

The explicit command is also supported:

    python main.py social-context

The global device option accepts automatic selection, CPU, NVIDIA CUDA, or
ROCm/Radeon through PyTorch's CUDA device namespace:

    python main.py --device auto social-context
    python main.py --device cpu social-context
    python main.py --device cuda:0 social-context

Additional options are:

    --video PATH
    --output PATH
    --max-frames N

The application processes each selected video frame once. Main owns video
reading, scene-label sampling/smoothing, overlays, final resizing, and video
writing. The scene model is loaded from:

    models/resnet18_scene_classifier.pth

The activity model is loaded from:

    models/classifier.pt
    models/dinov3-vits16-pretrain-lvd1689m/

For each observed social-context group, main.py creates the exact group crop,
runs activity inference on the selected device, and adds the successful result
to that group's JSON record. The output video shows all predicted activity
labels with their confidence percentages; groups with no predicted labels have
no activity overlay.

Scene predictions remain in the JSON output as the raw class_id, label, and
confidence values. The visible scene overlay uses the smoothed label. To tune
scene display behavior, edit SCENE_SAMPLE_EVERY_N_FRAMES and
SCENE_SMOOTHING_WINDOW in main.py.
