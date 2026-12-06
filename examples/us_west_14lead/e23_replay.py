"""Load the original E23 feature prefix without executing training or prediction writes.

Only path assignments and the requested feature variant are replaced. Original
AST nodes retain their filename and line numbers. Missing fitted correction
weights must be supplied separately; v7_weights_main contains the base model.
"""
from pathlib import Path
import ast
import hashlib
import types


def load_feature_pipeline(source, weights, model_tables, raw, variant="h10", substep=1):
    source, weights = Path(source), Path(weights)
    text = source.read_text(encoding="utf-8-sig")
    tree = ast.parse(text, filename=str(source))
    prefix = []
    found_stop = False
    replacements = {"VARIANT": repr(variant), "W": f"np.load({str(weights)!r})",
                    "OUT": repr(str(model_tables)), "DATA": repr(str(raw)),
                    "BASE_MODE": repr("m0"), "SUBSTEP": repr(int(substep)),
                    "SUF": repr("m0f")}
    seen = set()
    for node in tree.body:
        targets = [t.id for t in node.targets if isinstance(t, ast.Name)] if isinstance(node, ast.Assign) else []
        if "CKPT" in targets:
            found_stop = True
            break
        if len(targets) == 1 and targets[0] in replacements:
            node.value = ast.copy_location(ast.parse(replacements[targets[0]], mode="eval").body, node.value)
            seen.add(targets[0])
        prefix.append(node)
    assert found_stop, "Original training boundary not found"
    assert seen == set(replacements), (seen, set(replacements))
    # The source is local scientific code. Retain exactly the pre-training
    # definitions, never import or execute the original top-level training run.
    module = ast.fix_missing_locations(ast.Module(body=prefix, type_ignores=[]))
    namespace = {"__name__": "e23_extracted_features", "__file__": str(source)}
    exec(compile(module, str(source), "exec"), namespace)
    assert namespace["F_H"] == 347 if variant == "h10" else True
    namespace["SOURCE_SHA256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    namespace["WEIGHTS_SHA256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
    namespace["NOTE"] = "W is the climatological base; WH fitted correction heads are not in this prefix"
    return types.SimpleNamespace(**namespace)


def array_schema(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as z:
        return {k: {"shape": list(z[k].shape), "dtype": str(z[k].dtype)} for k in z.files}


def quantization_check(raw_deg, stored_deg):
    import numpy as np
    raw = np.asarray(raw_deg)
    stored = np.asarray(stored_deg)
    assert raw.shape == stored.shape
    rounded = raw.astype(np.float16).astype(np.float32)
    distance = lambda a, b: np.abs((a.astype(np.float64) - b + 180) % 360 - 180)
    return {"max_circular_raw_vs_stored_deg": float(np.max(distance(raw, stored))),
            "max_circular_fp16_roundtrip_vs_stored_deg": float(np.max(distance(rounded, stored))),
            "exact_fp16_roundtrip_match": bool(np.array_equal(rounded, stored.astype(np.float32), equal_nan=True))}
