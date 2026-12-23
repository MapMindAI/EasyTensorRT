"""Export FlexGlue to ONNX for the `flexglue_descriptor` and `flexglue_matcher` Triton models.

Wraps the exporter of https://github.com/cvg/FlexGlue. Unlike the released ONNX
files, the graphs use only standard operators, which TensorRT can build, and run
in float16 inside float32 inputs and outputs. The thresholds have shape [1]
instead of being scalars. The weights are downloaded on the first run.

Usage:
    git clone https://github.com/cvg/FlexGlue && git -C FlexGlue checkout 9992029
    pip install torch==2.6.0 onnx==1.23.2 onnxscript==0.7.2 opencv-python matplotlib
    python model_export/export_flexglue.py FlexGlue
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import onnx
import onnxscript.optimizer
import torch

MODEL_REPOSITORY = Path(__file__).resolve().parents[1] / "model_repository"
IMAGE_SIZE = (512, 512)
OPSET = 18
ATTENTION_CHUNK_SIZE = 1024


def load_exporter(flexglue_dir):
    sys.path.insert(0, str(flexglue_dir))
    # Loaded by path: its directory is named onnx, as the package it imports.
    spec = importlib.util.spec_from_file_location(
        "flexglue_export", flexglue_dir / "onnx" / "export.py"
    )
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    return exporter


def resolve_cast_like(path):
    """Replace CastLike by Cast: ONNX Runtime mistypes it in float16 graphs on the CPU."""
    model = onnx.load(str(path))
    graph = onnx.shape_inference.infer_shapes(model).graph
    types = {
        value.name: value.type.tensor_type.elem_type
        for value in (*graph.value_info, *graph.input, *graph.output)
    }
    types.update((tensor.name, tensor.data_type) for tensor in graph.initializer)
    for node in model.graph.node:
        if node.op_type == "CastLike":
            target_type = types[node.input.pop()]
            node.op_type = "Cast"
            node.attribute.append(onnx.helper.make_attribute("to", target_type))
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def fold_constants(path):
    """TensorRT needs constant axes, which the exporter leaves as expressions."""
    model = onnxscript.optimizer.optimize(onnx.load(str(path)))
    del model.graph.value_info[:]
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


class HalfDescriptor(torch.nn.Module):
    """Dense features in float16, from and to float32."""

    def __init__(self, descriptor):
        super().__init__()
        self.descriptor = descriptor.half()

    def forward(self, image):
        return self.descriptor.encode(image.half()).float()


def export_descriptor(exporter, output):
    descriptor = exporter.DINOv3Descriptor(resize=IMAGE_SIZE).eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        HalfDescriptor(descriptor).eval(),
        (torch.rand(1, 3, *IMAGE_SIZE),),
        str(output),
        input_names=["image"],
        output_names=["features"],
        opset_version=OPSET,
        dynamo=True,
        external_data=False,
    )
    resolve_cast_like(output)
    print(f"Wrote {output}")


def chunked_attention(query, key, value):
    """Attention on (B, N, H, D) tensors, a chunk of queries at a time to bound GPU memory."""
    query, key, value = (x.transpose(1, 2) for x in (query, key, value))
    key = key.transpose(-2, -1) / key.shape[-1] ** 0.5
    chunks = []
    # Sliced, not split: TensorRT does not support the ONNX sequences of a split.
    for start in range(0, query.shape[2], ATTENTION_CHUNK_SIZE):
        logits = query[:, :, start : start + ATTENTION_CHUNK_SIZE] @ key
        # TensorRT can give NaN without this; amax would run ONNX Runtime out of memory.
        logits = logits - torch.nn.functional.max_pool2d(logits, (1, key.shape[-1]))
        chunks.append(torch.softmax(logits, dim=-1) @ value)
    return torch.cat(chunks, dim=2).transpose(1, 2).flatten(-2)


def export_matcher(exporter, output):
    class Matcher(exporter.SparseMatcherONNX):
        def match_tokens(self, *inputs):
            thresholds = [threshold.reshape(()) for threshold in inputs[-3:]]
            return super().match_tokens(*inputs[:-3], *thresholds)

    make_scalar_inputs = exporter.dummy_matcher_inputs

    def make_inputs(size):
        inputs = make_scalar_inputs(size)
        return (*inputs[:-3], *(threshold.reshape(1) for threshold in inputs[-3:]))

    exporter.modules.attention = chunked_attention
    exporter.SparseMatcherONNX = Matcher
    exporter.dummy_matcher_inputs = make_inputs
    matcher = exporter.FlexGlue(describe=False, mp=None).eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    exporter.export_matcher(matcher, output, IMAGE_SIZE, OPSET, fp16=True, fused=False)
    resolve_cast_like(output)
    fold_constants(output)
    print(f"Wrote {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("flexglue_dir", type=Path, help="Clone of the FlexGlue repository")
    parser.add_argument("--output-dir", type=Path, default=MODEL_REPOSITORY)
    args = parser.parse_args()

    exporter = load_exporter(args.flexglue_dir.resolve())
    export_descriptor(
        exporter, args.output_dir / "flexglue_descriptor_onnx/1/flexglue_descriptor_512x512_fp16.onnx"
    )
    export_matcher(
        exporter, args.output_dir / "flexglue_matcher_onnx/1/flexglue_matcher_512x512_fp16.onnx"
    )


if __name__ == "__main__":
    main()
