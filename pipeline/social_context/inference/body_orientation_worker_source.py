GP_BODY_WORKER_SOURCE = r'''
import argparse
import json
import sys
import traceback
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--imgsz', type=int, default=1024)
    parser.add_argument('--half', action='store_true')
    args = parser.parse_args()
    protocol_out = sys.stdout
    sys.stdout = sys.stderr

    def send(value):
        protocol_out.write(json.dumps(value, allow_nan=False) + '\n')
        protocol_out.flush()

    try:
        sys.path.insert(0, str(Path(args.repo).resolve()))
        import cv2
        import numpy as np
        import torch
        import torch.nn as nn
        from models.common import Conv
        from utils.augmentations import letterbox
        from utils.general import non_max_suppression, scale_coords

        device = torch.device(args.device)
        if device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('JointBDOE requires the selected CUDA device.')
        torch.set_num_threads(2)

        checkpoint = torch.load(args.weights, map_location='cpu', weights_only=False)
        model = checkpoint.get('ema')
        if model is None:
            model = checkpoint['model']
        model = model.float().eval()
        for module in model.modules():
            if isinstance(module, nn.Upsample) and not hasattr(module, 'recompute_scale_factor'):
                module.recompute_scale_factor = None
            if isinstance(module, Conv):
                module._non_persistent_buffers_set = set()
        model = model.fuse().eval().to(device)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        half = bool(args.half and device.type == 'cuda')
        if half:
            model.half()
        stride = int(model.stride.max())
        imgsz = int(np.ceil(args.imgsz / stride) * stride)
        detection_head = model.model[-1]
        if int(getattr(detection_head, 'num_angles', 0)) != 1 or int(detection_head.no) != 7:
            raise RuntimeError('Expected the single-class, one-angle JointBDOE checkpoint.')
        warmed_shapes = set()
        send({'ready': True})
    except Exception:
        send({'error': traceback.format_exc()})
        return

    source = sys.stdin.buffer
    while True:
        line = source.readline()
        if not line:
            break
        try:
            request = json.loads(line)
            height, width = map(int, request['shape_hw'])
            byte_count = height * width * 3
            if height <= 0 or width <= 0 or byte_count > 200_000_000:
                raise ValueError('Invalid image size.')

            payload = source.read(byte_count)
            if len(payload) != byte_count:
                raise EOFError('Incomplete image payload.')
            bgr = np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3)
            padded = letterbox(bgr, new_shape=imgsz, auto=True, stride=stride)[0]
            array = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
            tensor = torch.from_numpy(array).to(device)
            tensor = tensor.half() if half else tensor.float()
            tensor = tensor.unsqueeze(0) / 255.0
            shape = tuple(tensor.shape)
            with torch.inference_mode():
                if shape not in warmed_shapes:
                    model(tensor, augment=False)
                    warmed_shapes.add(shape)
                prediction = model(tensor, augment=False)[0]
                output = non_max_suppression(
                    prediction, conf_thres=float(request['conf']),
                    iou_thres=float(request['nms_iou']),
                    max_det=int(request['max_det']), num_angles=1,
                )[0]
                detections = []
                if len(output):
                    output[:, :4] = scale_coords(tensor.shape[2:], output[:, :4].clone(), (height, width))
                    values = output.detach().float().cpu().numpy()
                    for row in values:
                        if not np.isfinite(row).all() or row[2] <= row[0] or row[3] <= row[1]:
                            continue
                        detections.append({
                            'box_xyxy': row[:4].tolist(),
                            'detection_confidence': float(row[4]),
                            'yaw_mebow_deg': float(row[6] * 360.0) % 360.0,
                        })
            send({'detections': detections})
        except Exception:
            send({'error': traceback.format_exc()})

if __name__ == '__main__':
    main()
'''
