"""
GTR: Gated Token Recurrence for Efficient Dense Prediction
Copyright (c) 2026 The GTR Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Image / video inference with ONNX Runtime. Same pre-processing, tasks and drawing as
torch_inf.py; the network and its postprocessor come from an ONNX file exported with

    python tensorrt_plugin/export_onnx.py -c <config> --resume <checkpoint> -o model.onnx \
        --gla primitive --postproc
"""

import os
import sys

import numpy as np
import onnxruntime as ort
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from engine.core import YAMLConfig
from torch_inf import IMAGE_EXTS, class_names, process_image, process_video

_NP_DTYPES = {'tensor(float)': np.float32, 'tensor(int64)': np.int64}


class OrtModel:
    """The (images, orig_target_sizes) -> postprocessed outputs callable torch_inf.py drives."""

    def __init__(self, path, providers=None):
        if hasattr(ort, 'preload_dlls'):
            ort.preload_dlls()      # CUDA / cuDNN from the nvidia-* wheels torch already uses
        if not providers:
            providers = [p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider') if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(path, providers=providers)
        types = {i.name: i.type for i in self.sess.get_inputs()}
        assert 'orig_target_sizes' in types, f'{path} has no postprocessor: export it with --postproc'
        assert types['images'] == 'tensor(float)', f'{path} takes {types["images"]} images: export it in fp32 without --uint8-input'
        self.dtypes = {k: _NP_DTYPES[v] for k, v in types.items()}

    def __call__(self, images, orig_target_sizes):
        feeds = {'images': images.numpy().astype(self.dtypes['images']),
                 'orig_target_sizes': orig_target_sizes.numpy().astype(self.dtypes['orig_target_sizes'])}
        return tuple(torch.from_numpy(o) for o in self.sess.run(None, feeds))


def main(args):
    cfg = YAMLConfig(args.config)
    task = cfg.yaml_cfg['task']
    model = OrtModel(args.onnx, args.providers)
    print(f'onnxruntime {ort.__version__}: {model.sess.get_providers()[0]}')
    normalize = any(k in cfg.yaml_cfg for k in ('ViTAdapter', 'ViTAdapterSpatialSwiGLU'))

    is_image = os.path.splitext(args.input)[-1].lower() in IMAGE_EXTS
    out_path = args.output or ('onnx_results.jpg' if is_image else 'onnx_results.mp4')
    process = process_image if is_image else process_video
    process(model, 'cpu', args.input, out_path, cfg.yaml_cfg['eval_spatial_size'], normalize, task,
            class_names(cfg), args.thrh)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type=str, required=True)
    parser.add_argument('--onnx', type=str, required=True)
    parser.add_argument('-i', '--input', type=str, required=True)
    parser.add_argument('-o', '--output', type=str, default=None)
    parser.add_argument('--providers', nargs='+', default=None,
                        help='ONNX Runtime execution providers in priority order (default: CUDA when available, then CPU)')
    parser.add_argument('-t', '--thrh', type=float, default=0.45,
                        help='score threshold; pose scores run lower than detection, try ~0.3')
    main(parser.parse_args())
