"""Compare an ONNX export against the PyTorch deploy model on the same input.

Same PyTorch reference and metrics as verify_trt.py: the unpatched eval model in fp32 (fla
Triton chunk_gla), with query heads also compared after sorting along the query axis.
Both sides run in IEEE fp32, because each one defaults to TF32 on the tensor cores and that
alone costs ~1e-3: Triton's tl.dot inside the fla kernels (TRITON_F32_DEFAULT), cuDNN
convolutions in PyTorch, and ONNX Runtime's CUDA provider (use_tf32).
The ONNX side runs in ONNX Runtime, or with `--runtime reference` in the pure-Python
reference implementation shipped with `onnx`: slow, but it runs LinearAttention graphs
where the installed ONNX Runtime predates opset 27 (onnxruntime < 1.32).

    python verify_onnx.py -c ../configs/det/coco_finetune/gtr_s.yml --onnx out/onnx/gtr_s_primitive.onnx
    python verify_onnx.py -c ../configs/det/coco_finetune/gtr_s.yml --onnx out/onnx/gtr_s_la.onnx --runtime reference
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..')))
sys.path.insert(0, HERE)
os.environ.setdefault('TRITON_F32_DEFAULT', 'ieee')     # before fla compiles its kernels

import numpy as np
import onnx
import torch

from export_onnx import RawWrapper, build_model, run_part
from gtr_onnx_patches import TASK_OUTPUTS
from verify_trt import compare

_NP_DTYPES = {'tensor(float)': np.float32, 'tensor(uint8)': np.uint8}


def run_onnx(path, feeds, runtime, providers):
    """Returns ({output name: tensor}, description of what ran it). ``feeds`` holds torch
    tensors; they are cast to the dtypes the graph declares."""
    if runtime == 'reference':
        from onnx.reference import ReferenceEvaluator
        m = onnx.load(path)
        types = {i.name: onnx.helper.tensor_dtype_to_np_dtype(i.type.tensor_type.elem_type) for i in m.graph.input}
        names = [o.name for o in m.graph.output]
        outs = ReferenceEvaluator(m).run(None, {k: v.cpu().numpy().astype(types[k]) for k, v in feeds.items() if k in types})
        return dict(zip(names, map(torch.as_tensor, outs))), f'onnx {onnx.__version__} reference evaluator'
    import onnxruntime as ort
    if hasattr(ort, 'preload_dlls'):
        ort.preload_dlls()      # CUDA / cuDNN from the nvidia-* wheels torch already uses
    if not providers:
        providers = [p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider') if p in ort.get_available_providers()]
    providers = [(p, {'use_tf32': 0}) if p == 'CUDAExecutionProvider' else p for p in providers]
    sess = ort.InferenceSession(path, providers=providers)
    types = {i.name: _NP_DTYPES[i.type] for i in sess.get_inputs()}
    names = [o.name for o in sess.get_outputs()]
    outs = sess.run(names, {k: v.cpu().numpy().astype(types[k]) for k, v in feeds.items() if k in types})
    return dict(zip(names, map(torch.as_tensor, outs))), f'onnxruntime {ort.__version__} {sess.get_providers()[0]}'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('-c', '--config', required=True)
    p.add_argument('--onnx', required=True)
    p.add_argument('--backbone', default='ViTAdapterSpatialSwiGLU')
    p.add_argument('--resume', default=None)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--part', default='full', help="graph exported with --part ('full' | 'backbone' | 'encoder' | 'blocks:N')")
    p.add_argument('--runtime', default='ort', choices=['ort', 'reference'],
                   help="'ort' (ONNX Runtime) or 'reference' (onnx.reference.ReferenceEvaluator)")
    p.add_argument('--providers', nargs='+', default=None,
                   help='ONNX Runtime execution providers in priority order (default: CUDA when available, then CPU)')
    p.add_argument('--json', default=None)
    args = p.parse_args()

    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)
    model, _, task, (H, W) = build_model(args.config, args.backbone, args.resume)
    model = model.cuda().eval().float()
    for m in model.modules():
        if hasattr(m, '_deploy_parallel_stages'):
            m._deploy_parallel_stages = False
    x = feed = torch.randn(1, 3, H, W, device='cuda')
    if onnx.load(args.onnx, load_external_data=False).graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.UINT8:
        # Exported with --uint8-input: the graph takes raw pixels and normalises them itself.
        # Feed pixels, and give the reference the same pixels through the export normalisation.
        feed = torch.randint(0, 256, (1, 3, H, W), dtype=torch.uint8, device='cuda')
        pre = RawWrapper(model, task, uint8_input=True).cuda()
        x = feed * pre.pre_scale + pre.pre_bias

    with torch.no_grad():                               # fp32 eager: fla Triton chunk_gla
        if args.part == 'full':
            ref = model(x)
            keys = TASK_OUTPUTS[task]
        else:
            outs = run_part(model, args.part, x)
            keys = [f'{args.part.replace(":", "")}_{i}' for i in range(len(outs))]
            ref = dict(zip(keys, outs))
            task = args.part

    out, runner = run_onnx(args.onnx, {'images': feed}, args.runtime, args.providers)

    sort_axis = 1 if task in {'detection', 'segmentation', 'obb', 'pose'} else None
    print(f'[verify] {os.path.basename(args.onnx)} ({runner}) vs torch fp32 (fla) ({task}, {H}x{W})')
    report = {}
    for k in keys:
        report[k] = r = compare(ref[k].cpu(), out[k], sort_axis=sort_axis)
        line = f"  {k:<16} {str(r['shape']):<22} cos={r['cos']:.6f} max_abs={r['max_abs']:.4g} (ref |mean|={r['ref_abs_mean']:.4g})"
        if 'sorted_cos' in r:
            line += f"  sorted_cos={r['sorted_cos']:.6f} sorted_max_abs={r['sorted_max_abs']:.4g}"
        print(line)
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(dict(config=args.config, onnx=args.onnx, task=task, runtime=runner, report=report), f, indent=2)


if __name__ == '__main__':
    main()
