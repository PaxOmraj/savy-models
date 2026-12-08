"""Rakentaa Sävyn käyttämän mallitiedoston emotion2vec+ base -mallista:

1. Luokittelija (9 × 768, virallisen mallin model.proj) liitetään verkkoon: kehysten keskiarvo
   → lineaarikerros → softmax. Tulosteet: "probs" [B, 9] ja "embedding" [B, 768].
   Kehyskohtaista tulostetta ei enää palauteta, joten puhelimeen ei siirry turhaa dataa.
2. Muuntajan MatMul-painot pakataan int8:ksi (dynaaminen kvantisointi, kanavakohtainen).
   Luokittelija ja konvoluutiokerrokset jäävät float32:ksi.

Käyttö: python -I build_app_model.py emotion2vec_plus_base.onnx emotion2vec_head.json out.onnx
"""
import json
import os
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic

HEAD_NODES = ["savy_pool", "savy_head_matmul", "savy_head_add", "savy_softmax"]


def add_head(src, head_path, dst):
    model = onnx.load(src)
    g = model.graph
    head = json.load(open(head_path))
    w = np.array(head["weight"], dtype=np.float32)  # [9, 768]
    b = np.array(head["bias"], dtype=np.float32)
    assert head["labels"][:5] == ["angry", "disgusted", "fearful", "happy", "neutral"], head["labels"]
    frames = g.output[0].name
    opset = next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))

    g.initializer.append(numpy_helper.from_array(w.T.copy(), "savy_head_w"))
    g.initializer.append(numpy_helper.from_array(b, "savy_head_b"))
    if opset >= 18:
        g.initializer.append(numpy_helper.from_array(np.array([1], dtype=np.int64), "savy_axes"))
        pool = helper.make_node("ReduceMean", [frames, "savy_axes"], ["embedding"], name="savy_pool", keepdims=0)
    else:
        pool = helper.make_node("ReduceMean", [frames], ["embedding"], name="savy_pool", axes=[1], keepdims=0)
    g.node.extend([
        pool,
        helper.make_node("MatMul", ["embedding", "savy_head_w"], ["savy_logits0"], name="savy_head_matmul"),
        helper.make_node("Add", ["savy_logits0", "savy_head_b"], ["savy_logits"], name="savy_head_add"),
        helper.make_node("Softmax", ["savy_logits"], ["probs"], name="savy_softmax", axis=-1),
    ])
    del g.output[:]
    g.output.extend([
        helper.make_tensor_value_info("probs", TensorProto.FLOAT, ["batch_size", 9]),
        helper.make_tensor_value_info("embedding", TensorProto.FLOAT, ["batch_size", 768]),
    ])
    model.doc_string = (
        "emotion2vec+ base (emotion2vec/emotion2vec_plus_base, FunASR Model License). "
        "Savy build: classifier head embedded, MatMul weights int8. Labels: " + ",".join(head["labels"])
    )
    onnx.checker.check_model(model)
    onnx.save(model, dst)


def main(src, head_path, dst):
    with tempfile.TemporaryDirectory() as tmp:
        with_head = os.path.join(tmp, "with_head.onnx")
        add_head(src, head_path, with_head)
        quantize_dynamic(
            with_head,
            dst,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul"],
            per_channel=True,
            nodes_to_exclude=HEAD_NODES,
        )
    print(f"{dst}: {os.path.getsize(dst):,} tavua")


if __name__ == "__main__":
    main(*sys.argv[1:4])
