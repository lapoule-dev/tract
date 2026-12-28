"""Makes the synthetic encoder, in f32 and in dynamic int8, and fetches the public models, checked by hash."""
import hashlib, os, urllib.request
import numpy as np, onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
from onnxruntime.quantization import quantize_dynamic, QuantType
HF = "https://huggingface.co/Xenova/"
PUBLIC = {
    "minilm_q8": ("all-MiniLM-L6-v2/resolve/main/onnx/model_int8.onnx", "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1"),
    "resnet50": ("resnet-50/resolve/main/onnx/model.onnx", "7e6fd9fa712c93139c2dab22fe109232d9fb760e3ddea117110f72de9d4f665a"),
    "resnet50_q8": ("resnet-50/resolve/main/onnx/model_quantized.onnx", "5cece77e014d3ff4b7175767614d448fc50b7804e9e8d47d192f69e357fdb232"),
    "minilm": ("all-MiniLM-L6-v2/resolve/main/onnx/model.onnx", "759c3cd2b7fe7e93933ad23c4c9181b7396442a2ed746ec7c1d46192c469c46e"),
}
def encoder(path, layers=4, d=256, heads=8, ff=1024, seq=1024, out=16):
    r = np.random.default_rng(0); init, nodes = [], []
    def k(name, v): init.append(nh.from_array(np.asarray(v), name)); return name
    def w(name, *s): return k(name, (r.standard_normal(s) / np.sqrt(s[0])).astype("f4"))
    def n(op, i, o, **a): nodes.append(h.make_node(op, i, [o], name=o, **a)); return o
    k("s1", np.array([1, seq, heads, d // heads])); k("s2", np.array([1, seq, d]))
    k("sc", np.float32((d // heads) ** -.5)); k("hf", np.float32(.5)); k("one", np.float32(1)); k("sq", np.float32(2 ** -.5))
    x = "x"
    for l in range(layers):
        norm = lambda i, s: n("LayerNormalization", [i, k(f"g{s}_{l}", np.ones(d, "f4")), k(f"b{s}_{l}", np.zeros(d, "f4"))], f"n{s}_{l}", axis=-1)
        a = norm(x, "a")
        def head(s, perm): return n("Transpose", [n("Reshape", [n("MatMul", [a, w(f"w{s}_{l}", d, d)], f"{s}_{l}"), "s1"], f"{s}r_{l}")], f"{s}t_{l}", perm=perm)
        q, key, v = head("q", [0, 2, 1, 3]), head("k", [0, 2, 3, 1]), head("v", [0, 2, 1, 3])
        s = n("Softmax", [n("Mul", [n("MatMul", [q, key], f"a0_{l}"), "sc"], f"a1_{l}")], f"a2_{l}", axis=-1)
        o = n("Reshape", [n("Transpose", [n("MatMul", [s, v], f"o0_{l}")], f"o1_{l}", perm=[0, 2, 1, 3]), "s2"], f"o2_{l}")
        x = n("Add", [x, n("MatMul", [o, w(f"wo_{l}", d, d)], f"o3_{l}")], f"p1_{l}")
        g = n("MatMul", [norm(x, "b"), w(f"f1_{l}", d, ff)], f"g0_{l}")
        e = n("Add", [n("Erf", [n("Mul", [g, "sq"], f"g1_{l}")], f"g2_{l}"), "one"], f"g3_{l}")
        x = n("Add", [x, n("MatMul", [n("Mul", [n("Mul", [g, e], f"g4_{l}"), "hf"], f"g5_{l}"), w(f"f2_{l}", ff, d)], f"g6_{l}")], f"p_{l}")
    n("MatMul", [x, w("wy", d, out)], "y")
    f = lambda name, s: h.make_tensor_value_info(name, T.FLOAT, s)
    g = h.make_graph(nodes, "encoder", [f("x", [1, seq, d])], [f("y", [1, seq, out])], init)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=8); onnx.checker.check_model(m); onnx.save(m, path)
os.makedirs("models", exist_ok=True)
if not os.path.exists("models/encoder_q8.onnx"):
    encoder("models/encoder.onnx")
    quantize_dynamic("models/encoder.onnx", "models/encoder_q8.onnx", weight_type=QuantType.QInt8)
for name, (url, sha) in PUBLIC.items():
    p = f"models/{name}.onnx"
    if not os.path.exists(p): urllib.request.urlretrieve(HF + url, p)
    got = hashlib.sha256(open(p, "rb").read()).hexdigest()
    assert sha == got, f"{name}: {got}"
    print(name, got)
