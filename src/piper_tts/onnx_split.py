"""Three-stage ONNX splitter for Piper VITS voices.

Splits a standard Piper single-speaker (or multi-speaker) VITS `.onnx` voice
without duplicating weights into three stages so Python can inspect and edit
pre-ceil phoneme durations (`w`), inject deterministic/batched noise (`eps`),
and run Best-of-K candidate search over `flow` while running `enc_dp` and
HiFi-GAN `dec` only once:

    Stage A (`enc_dp.onnx`):
        inputs : input, input_lengths, scales, noise_dp [1, 2, N] (, sid)
        outputs: m_p [1, 192, N], logs_p [1, 192, N], w [1, 1, N]

    Stage P (NumPy, in Python):
        - Edit `w` (duration rules) -> integer `d = ceil(w) + delta`
        - Monotonic expand via `np.repeat` -> mu, sd [192, T]
        - Sample / inject `eps` [K, 192, T] -> `z_p` [K, 192, T], `y_mask` [K, 1, T]

    Stage B (`flow.onnx`):
        inputs : z_p [K, 192, T], y_mask [K, 1, T] (, sid)
        outputs: z [K, 192, T]

    Stage C (`dec.onnx`):
        inputs : z [1, 192, T] (, sid)
        outputs: output [1, 1, 1, T*256]

Extracted subgraphs are cached on disk keyed by the source model's SHA-256
prefix so shape inference only runs once per voice file.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

_LOGGER = logging.getLogger(__name__)

# Canonical tensor names for the extracted stages
TENSOR_NOISE_DP = "noise_dp"
TENSOR_M_P = "m_p"
TENSOR_LOGS_P = "logs_p"
TENSOR_W = "w"
TENSOR_Z_P = "z_p"
TENSOR_Y_MASK = "y_mask"
TENSOR_Z = "z"
TENSOR_OUTPUT = "output"

CACHE_SCHEMA_VERSION = "v1"


@dataclass(frozen=True)
class GraphAnchors:
    """Detected boundary tensor and node names inside a Piper VITS ONNX graph."""

    ceil_node_name: str
    w_name: str
    rng_dp_node_name: str
    rng_dp_out_name: str
    rng_prior_node_name: str
    rng_prior_out_name: str
    m_p_name: str
    logs_p_name: str
    z_p_name: str
    y_mask_name: str
    z_name: str
    output_name: str
    has_sid: bool


@dataclass(frozen=True)
class SplitModelPaths:
    """Paths to the three cached ONNX stage files."""

    cache_dir: Path
    sha256_prefix: str
    enc_dp_path: Path
    flow_path: Path
    dec_path: Path


def _file_sha256_prefix(path: Path, length: int = 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def _rename_tensor(graph, old_name: str, new_name: str) -> None:
    if old_name == new_name:
        return
    for node in graph.node:
        node.input[:] = [new_name if x == old_name else x for x in node.input]
        node.output[:] = [new_name if x == old_name else x for x in node.output]
    for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
        if vi.name == old_name:
            vi.name = new_name
    for init in graph.initializer:
        if init.name == old_name:
            init.name = new_name


def _set_dynamic_batch(graph, tensor_names: List[str], batch_sym: str = "batch_size") -> None:
    """Ensure dim 0 of selected inputs/outputs is symbolic so K>1 batching works."""
    target = set(tensor_names)
    for vi in list(graph.input) + list(graph.output):
        if vi.name in target and vi.type.HasField("tensor_type"):
            dims = vi.type.tensor_type.shape.dim
            if len(dims) > 0:
                dims[0].ClearField("dim_value")
                dims[0].dim_param = batch_sym


def _trace_through_align(
    expanded_tensor: str, producer: Dict[str, Tuple[int, object]]
) -> str:
    """Walk back from m_p_exp or logs_p_exp through Transpose <- MatMul <- Transpose -> src."""
    # Pattern in VITS ONNX export:
    #   src (1, 192, N) -> Transpose -> MatMul(attn, src_T) -> Transpose -> expanded (1, 192, T)
    cur = expanded_tensor
    if cur not in producer:
        raise ValueError(f"Cannot trace expanded tensor {expanded_tensor!r}")
    _, n_t2 = producer[cur]
    if n_t2.op_type == "Transpose":
        cur = n_t2.input[0]
    _, n_mm = producer[cur]
    if n_mm.op_type != "MatMul":
        raise ValueError(
            f"Expected MatMul when tracing {expanded_tensor!r}, got {n_mm.op_type}"
        )
    # One MatMul input is attn (from Cast/If), the other is Transpose(m_p or logs_p)
    for inp in n_mm.input:
        if inp in producer and producer[inp][1].op_type == "Transpose":
            return producer[inp][1].input[0]
    raise ValueError(f"Could not find Transpose input to MatMul {n_mm.name}")


def detect_anchors(model) -> GraphAnchors:
    """Auto-detect all split boundary tensors/nodes in a Piper VITS ONNX model."""
    g = model.graph
    producer: Dict[str, Tuple[int, object]] = {}
    consumers: Dict[str, List[Tuple[int, object]]] = {}
    for idx, node in enumerate(g.node):
        for out in node.output:
            producer[out] = (idx, node)
        for inp in node.input:
            consumers.setdefault(inp, []).append((idx, node))

    # 1. Unique Ceil node -> w (pre-ceil durations)
    ceils = [(i, n) for i, n in enumerate(g.node) if n.op_type == "Ceil"]
    if len(ceils) != 1:
        raise ValueError(f"Expected 1 Ceil node, found {len(ceils)}")
    ceil_idx, ceil_node = ceils[0]
    w_name = ceil_node.input[0]

    # 2. Exactly two RandomNormalLike nodes: dp (before Ceil) and prior (after Ceil)
    rngs = [(i, n) for i, n in enumerate(g.node) if n.op_type == "RandomNormalLike"]
    before_ceil = [(i, n) for i, n in rngs if i < ceil_idx]
    after_ceil = [(i, n) for i, n in rngs if i > ceil_idx]
    if len(before_ceil) != 1 or len(after_ceil) != 1:
        raise ValueError(
            f"Expected 1 RandomNormalLike before Ceil and 1 after, got "
            f"{len(before_ceil)} and {len(after_ceil)}"
        )
    _, rng_dp_node = before_ceil[0]
    _, rng_prior_node = after_ceil[0]

    # 3. Prior block: m_p_exp is input to rng_prior; Add(m_p_exp, noise*exp(logs_p_exp)*ns) -> z_p
    m_p_exp_name = rng_prior_node.input[0]
    m_p_name = _trace_through_align(m_p_exp_name, producer)

    # Walk forward from rng_prior_node.output[0] -> Mul(noise, exp(logs_p_exp)) -> Mul(..., ns) -> Add(m_p_exp, ...)
    mul1_list = consumers.get(rng_prior_node.output[0], [])
    if len(mul1_list) != 1 or mul1_list[0][1].op_type != "Mul":
        raise ValueError("Unexpected consumer of prior RandomNormalLike")
    mul1 = mul1_list[0][1]
    other_in = [x for x in mul1.input if x != rng_prior_node.output[0]][0]
    if other_in not in producer or producer[other_in][1].op_type != "Exp":
        raise ValueError("Expected Exp(logs_p_exp) paired with prior RandomNormalLike")
    logs_p_exp_name = producer[other_in][1].input[0]
    logs_p_name = _trace_through_align(logs_p_exp_name, producer)

    # Follow mul1 -> mul2 (noise_scale) -> Add -> z_p
    cur_t = mul1.output[0]
    z_p_name = None
    for _ in range(4):
        c_list = consumers.get(cur_t, [])
        if len(c_list) != 1:
            break
        _, cn = c_list[0]
        cur_t = cn.output[0]
        if cn.op_type == "Add" and m_p_exp_name in cn.input:
            z_p_name = cur_t
            break
    if not z_p_name:
        raise ValueError("Could not detect z_p Add node at end of prior")

    # 4. Detect y_mask: second input to the Mul right after the first flow Conv (`flow.flows.*.pre.weight`)
    y_mask_name = None
    for idx, node in enumerate(g.node):
        if node.op_type == "Conv" and any(
            inp.startswith("flow.") and inp.endswith(".pre.weight") for inp in node.input
        ):
            for _, cn in consumers.get(node.output[0], []):
                if cn.op_type == "Mul":
                    others = [x for x in cn.input if x != node.output[0]]
                    if others:
                        y_mask_name = others[0]
                        break
            if y_mask_name:
                break
    if not y_mask_name:
        raise ValueError("Could not detect flow y_mask tensor")

    # 5. Detect decoder input z: input[0] of Conv using `dec.conv_pre.weight`
    z_name = None
    for node in g.node:
        if node.op_type == "Conv" and (
            "dec.conv_pre.weight" in node.input
            or ("conv_pre" in node.name and node.name.startswith("/dec/"))
        ):
            z_name = node.input[0]
            break
    if not z_name:
        raise ValueError("Could not detect decoder input (dec.conv_pre)")

    input_names = {vi.name for vi in g.input}
    output_name = g.output[0].name

    return GraphAnchors(
        ceil_node_name=ceil_node.name,
        w_name=w_name,
        rng_dp_node_name=rng_dp_node.name,
        rng_dp_out_name=rng_dp_node.output[0],
        rng_prior_node_name=rng_prior_node.name,
        rng_prior_out_name=rng_prior_node.output[0],
        m_p_name=m_p_name,
        logs_p_name=logs_p_name,
        z_p_name=z_p_name,
        y_mask_name=y_mask_name,
        z_name=z_name,
        output_name=output_name,
        has_sid="sid" in input_names,
    )


def replace_rng_with_input(model, node_name: str, new_input_name: Optional[str] = None) -> str:
    """Replace a RandomNormalLike node with an explicit float32 graph input."""
    import onnx
    from onnx import TensorProto, helper

    g = model.graph
    node = next(n for n in g.node if n.name == node_name)
    out = node.output[0]
    g.node.remove(node)

    vi = next((v for v in g.value_info if v.name == out), None)
    if vi is not None:
        g.value_info.remove(vi)
    else:
        vi = helper.make_tensor_value_info(out, TensorProto.FLOAT, None)
    g.input.append(vi)

    if new_input_name and new_input_name != out:
        _rename_tensor(g, out, new_input_name)
        return new_input_name
    return out


def build_reference_deterministic_monolith(model_path: Path):
    """Return an in-memory ModelProto with BOTH RandomNormalLike replaced by inputs.

    Used purely for bit-exact / <1e-4 parity tests against the 3-stage split.
    Inputs added: `noise_dp` [1, 2, N] and `noise_prior` [1, 192, T].
    """
    import onnx

    m = onnx.shape_inference.infer_shapes(onnx.load(str(model_path)))
    anchors = detect_anchors(m)
    replace_rng_with_input(m, anchors.rng_dp_node_name, TENSOR_NOISE_DP)
    replace_rng_with_input(m, anchors.rng_prior_node_name, "noise_prior")
    return m, anchors


def split_voice_three_stage(
    model_path: Path,
    cache_root: Optional[Path] = None,
    force: bool = False,
) -> SplitModelPaths:
    """Split a Piper VITS ONNX model into `enc_dp`, `flow`, and `dec` with SHA-256 caching."""
    import onnx
    from onnx.utils import Extractor

    model_path = Path(model_path).resolve()
    sha = _file_sha256_prefix(model_path)
    if cache_root is None:
        cache_root = model_path.parent / ".onnx_split_cache"
    cache_dir = Path(cache_root) / f"{model_path.stem}_{sha}_{CACHE_SCHEMA_VERSION}"
    paths = SplitModelPaths(
        cache_dir=cache_dir,
        sha256_prefix=sha,
        enc_dp_path=cache_dir / "enc_dp.onnx",
        flow_path=cache_dir / "flow.onnx",
        dec_path=cache_dir / "dec.onnx",
    )

    if (
        not force
        and paths.enc_dp_path.exists()
        and paths.flow_path.exists()
        and paths.dec_path.exists()
    ):
        return paths

    cache_dir.mkdir(parents=True, exist_ok=True)
    _LOGGER.info("Splitting %s into 3 stages (cache: %s)...", model_path.name, cache_dir)

    m = onnx.shape_inference.infer_shapes(onnx.load(str(model_path)))
    anchors = detect_anchors(m)

    # Replace dp's RandomNormalLike with explicit graph input `noise_dp`
    replace_rng_with_input(m, anchors.rng_dp_node_name, TENSOR_NOISE_DP)

    extractor = Extractor(m)

    # --- Stage A: enc_dp ---
    enc_inputs = ["input", "input_lengths", "scales", TENSOR_NOISE_DP]
    if anchors.has_sid:
        enc_inputs.append("sid")
    enc_outputs = [anchors.m_p_name, anchors.logs_p_name, anchors.w_name]
    enc_dp = extractor.extract_model(enc_inputs, enc_outputs)
    _rename_tensor(enc_dp.graph, anchors.m_p_name, TENSOR_M_P)
    _rename_tensor(enc_dp.graph, anchors.logs_p_name, TENSOR_LOGS_P)
    _rename_tensor(enc_dp.graph, anchors.w_name, TENSOR_W)

    # Validate strict boundary for Stage A
    actual_a_in = [vi.name for vi in enc_dp.graph.input]
    if set(actual_a_in) != set(enc_inputs):
        raise RuntimeError(
            f"Stage A boundary leak! Expected inputs {enc_inputs}, got {actual_a_in}"
        )

    # --- Stage B: flow ---
    flow_inputs = [anchors.z_p_name, anchors.y_mask_name]
    if anchors.has_sid:
        flow_inputs.append("sid")
    flow = extractor.extract_model(flow_inputs, [anchors.z_name])
    _rename_tensor(flow.graph, anchors.z_p_name, TENSOR_Z_P)
    _rename_tensor(flow.graph, anchors.y_mask_name, TENSOR_Y_MASK)
    _rename_tensor(flow.graph, anchors.z_name, TENSOR_Z)
    _set_dynamic_batch(flow.graph, [TENSOR_Z_P, TENSOR_Y_MASK, TENSOR_Z])

    actual_b_in = [vi.name for vi in flow.graph.input]
    if len(actual_b_in) != len(flow_inputs):
        raise RuntimeError(
            f"Stage B boundary leak! Expected {len(flow_inputs)} inputs ({flow_inputs}), "
            f"got {actual_b_in}"
        )

    # --- Stage C: dec ---
    dec_inputs = [anchors.z_name]
    if anchors.has_sid:
        dec_inputs.append("sid")
    dec = extractor.extract_model(dec_inputs, [anchors.output_name])
    _rename_tensor(dec.graph, anchors.z_name, TENSOR_Z)
    if anchors.output_name != TENSOR_OUTPUT:
        _rename_tensor(dec.graph, anchors.output_name, TENSOR_OUTPUT)

    actual_c_in = [vi.name for vi in dec.graph.input]
    if len(actual_c_in) != len(dec_inputs):
        raise RuntimeError(
            f"Stage C boundary leak! Expected {len(dec_inputs)} inputs ({dec_inputs}), "
            f"got {actual_c_in}"
        )

    onnx.save(enc_dp, str(paths.enc_dp_path))
    onnx.save(flow, str(paths.flow_path))
    onnx.save(dec, str(paths.dec_path))
    return paths


def expand_prior_numpy(
    m_p: np.ndarray,
    logs_p: np.ndarray,
    durations: np.ndarray,
    noise_scale: float,
    eps: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
    k: int = 1,
    frame_gain: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bit-exact NumPy replacement for VITS `align + prior` (`np.repeat`).

    Args:
        m_p: (1, 192, N) float32 mean from Stage A.
        logs_p: (1, 192, N) float32 log-std from Stage A.
        durations: (N,) or (1, 1, N) integer frame counts >= 0.
        noise_scale: scalar noise multiplier (scales[0]).
        eps: optional pre-generated standard normal noise of shape (K, 192, T).
        rng: np.random.Generator used when `eps` is None.
        k: number of candidates (ignored if `eps` is provided).
        frame_gain: optional per-frame noise multiplier of shape (T,).

    Returns:
        (z_p [K, 192, T], y_mask [K, 1, T], eps [K, 192, T]) — all contiguous float32.
    """
    d = np.asarray(durations, dtype=np.int64).reshape(-1)
    total_frames = int(d.sum())
    if total_frames < 1:
        # Match graph's clamp_min(sum(w_ceil), 1)
        d = d.copy()
        d[0] = max(int(d[0]), 1)
        total_frames = int(d.sum())

    mu = np.repeat(m_p[0], d, axis=1)  # (192, T)
    sd = np.exp(np.repeat(logs_p[0], d, axis=1))  # (192, T)

    if eps is None:
        if rng is None:
            rng = np.random.default_rng()
        eps = rng.standard_normal((k, mu.shape[0], total_frames), dtype=np.float32)
    else:
        eps = np.asarray(eps, dtype=np.float32)
        if eps.ndim == 2:
            eps = eps[None, :, :]
        k = eps.shape[0]

    ns = np.float32(noise_scale)
    if frame_gain is not None:
        ns = (ns * np.asarray(frame_gain, dtype=np.float32))[None, None, :]

    z_p = np.ascontiguousarray(mu[None, :, :] + eps * sd[None, :, :] * ns, dtype=np.float32)
    y_mask = np.ones((k, 1, total_frames), dtype=np.float32)
    return z_p, y_mask, eps


class SplitPiperRunner:
    """Three-stage ONNX Runtime runner for a split Piper voice."""

    def __init__(
        self,
        model_path: Path,
        num_threads: int = 6,
        allow_spinning: bool = False,
        cache_root: Optional[Path] = None,
        force_resplit: bool = False,
    ) -> None:
        import onnxruntime as ort

        self.paths = split_voice_three_stage(
            model_path, cache_root=cache_root, force=force_resplit
        )

        def _make_session(p: Path) -> ort.InferenceSession:
            so = ort.SessionOptions()
            so.intra_op_num_threads = num_threads
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if not allow_spinning:
                so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            return ort.InferenceSession(
                str(p), sess_options=so, providers=["CPUExecutionProvider"]
            )

        self.sess_enc_dp = _make_session(self.paths.enc_dp_path)
        self.sess_flow = _make_session(self.paths.flow_path)
        self.sess_dec = _make_session(self.paths.dec_path)

    def run_enc_dp(
        self,
        phoneme_ids: List[int],
        scales: Tuple[float, float, float] = (0.667, 1.0, 0.8),
        noise_dp: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
        sid: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(phoneme_ids)
        if noise_dp is None:
            if rng is None:
                rng = np.random.default_rng()
            noise_dp = rng.standard_normal((1, 2, n), dtype=np.float32)
        else:
            noise_dp = np.ascontiguousarray(noise_dp, dtype=np.float32)

        feeds = {
            "input": np.array([phoneme_ids], dtype=np.int64),
            "input_lengths": np.array([n], dtype=np.int64),
            "scales": np.array(scales, dtype=np.float32),
            TENSOR_NOISE_DP: noise_dp,
        }
        if sid is not None:
            feeds["sid"] = np.array([sid], dtype=np.int64)
        m_p, logs_p, w = self.sess_enc_dp.run(None, feeds)
        return m_p, logs_p, w

    def run_flow(
        self,
        z_p: np.ndarray,
        y_mask: np.ndarray,
        sid: Optional[int] = None,
    ) -> np.ndarray:
        feeds = {
            TENSOR_Z_P: np.ascontiguousarray(z_p, dtype=np.float32),
            TENSOR_Y_MASK: np.ascontiguousarray(y_mask, dtype=np.float32),
        }
        if sid is not None:
            feeds["sid"] = np.array([sid], dtype=np.int64)
        (z,) = self.sess_flow.run(None, feeds)
        return z

    def run_dec(self, z: np.ndarray, sid: Optional[int] = None) -> np.ndarray:
        if z.ndim == 2:
            z = z[None, :, :]
        feeds = {TENSOR_Z: np.ascontiguousarray(z, dtype=np.float32)}
        if sid is not None:
            feeds["sid"] = np.array([sid], dtype=np.int64)
        (audio,) = self.sess_dec.run(None, feeds)
        return audio
