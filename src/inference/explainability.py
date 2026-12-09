"""In-memory ONNX CAM / Grad-CAM explainability without requiring PyTorch at runtime."""

from __future__ import annotations

import struct
from typing import Any

import cv2
import numpy as np


def _encode_varint(val: int) -> bytes:
    out = bytearray()
    while val >= 0x80:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    out.append(val)
    return bytes(out)


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _parse_proto_fields(buf: bytes) -> list[tuple[int, int, Any]]:
    pos = 0
    fields: list[tuple[int, int, Any]] = []
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            v, pos = _read_varint(buf, pos)
        elif wt == 1:
            v = buf[pos : pos + 8]
            pos += 8
        elif wt == 2:
            length, pos = _read_varint(buf, pos)
            v = buf[pos : pos + length]
            pos += length
        elif wt == 5:
            v = buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt}")
        fields.append((fn, wt, v))
    return fields


def _encode_proto_fields(fields: list[tuple[int, int, Any]]) -> bytes:
    out = bytearray()
    for fn, wt, v in fields:
        out.extend(_encode_varint((fn << 3) | wt))
        if wt == 0:
            out.extend(_encode_varint(int(v)))
        elif wt in (1, 5):
            out.extend(v)
        elif wt == 2:
            out.extend(_encode_varint(len(v)))
            out.extend(v)
    return bytes(out)


def _build_float_value_info(name: str) -> bytes:
    # ValueInfoProto: name (field 1, string), type TypeProto (field 2) -> tensor_type (field 1) -> elem_type=1 (field 1)
    tensor_type = _encode_proto_fields([(1, 0, 1)])  # FLOAT
    type_proto = _encode_proto_fields([(1, 2, tensor_type)])
    return _encode_proto_fields([(1, 2, name.encode("utf-8")), (2, 2, type_proto)])


def _decode_tensor_proto(t_bytes: bytes) -> tuple[str, tuple[int, ...], np.ndarray]:
    fields = _parse_proto_fields(t_bytes)
    dims: list[int] = []
    name = ""
    raw_data = b""
    float_data: list[float] = []
    data_type = 1
    for fn, wt, v in fields:
        if fn == 1 and wt == 0:
            dims.append(int(v))
        elif fn == 1 and wt == 2:
            # packed int64 dims
            p = 0
            while p < len(v):
                dv, p = _read_varint(v, p)
                dims.append(int(dv))
        elif fn == 2:
            data_type = int(v)
        elif fn == 4 and wt == 2:
            for i in range(0, len(v), 4):
                float_data.append(struct.unpack("<f", v[i : i + 4])[0])
        elif fn == 4 and wt == 5:
            float_data.append(struct.unpack("<f", v)[0])
        elif fn == 8:
            name = v.decode("utf-8", errors="ignore")
        elif fn == 9:
            raw_data = v
    if raw_data and data_type == 1:
        arr = np.frombuffer(raw_data, dtype=np.float32).copy()
    elif float_data:
        arr = np.array(float_data, dtype=np.float32)
    else:
        arr = np.empty((0,), dtype=np.float32)
    if dims and arr.size == int(np.prod(dims)):
        arr = arr.reshape(tuple(dims))
    return name, tuple(dims), arr


def patch_resnet_onnx_for_cam(onnx_bytes: bytes) -> tuple[bytes, np.ndarray | None, str | None]:
    """Expose pre-GAP convolutional feature maps and extract classifier linear weights in memory.

    Does not touch the underlying .onnx file on disk and preserves logit outputs bit-for-bit.
    Returns (patched_onnx_bytes, fc_weights_[C, K] or None, feature_tensor_name or None).
    """
    try:
        model_fields = _parse_proto_fields(onnx_bytes)
        graph_idx = next(i for i, (fn, _, _) in enumerate(model_fields) if fn == 7)
        graph_fields = _parse_proto_fields(model_fields[graph_idx][2])

        nodes = [v for fn, _, v in graph_fields if fn == 1]
        inits = [v for fn, _, v in graph_fields if fn == 5]

        # Locate GlobalAveragePool node and final Gemm/MatMul classifier weight tensor
        gap_input_tensor: str | None = None
        weight_init_name: str | None = None
        for nb in nodes:
            nf = _parse_proto_fields(nb)
            op = next((v.decode("utf-8", errors="ignore") for fn, _, v in nf if fn == 4), "")
            ins = [v.decode("utf-8", errors="ignore") for fn, _, v in nf if fn == 1]
            if op == "GlobalAveragePool" and ins:
                gap_input_tensor = ins[0]
            if op in ("Gemm", "MatMul") and len(ins) >= 2:
                weight_init_name = ins[1]

        if gap_input_tensor is None or weight_init_name is None:
            return onnx_bytes, None, None

        fc_weights: np.ndarray | None = None
        for ib in inits:
            t_name, _dims, arr = _decode_tensor_proto(ib)
            if t_name == weight_init_name and arr.ndim == 2:
                # Gemm with transB=1 (PyTorch Linear default) stores [num_classes, channels]
                fc_weights = arr.astype(np.float32)
                break

        if fc_weights is None:
            return onnx_bytes, None, None

        # Append ValueInfoProto output entry for gap_input_tensor
        existing_outs = [
            next((v.decode("utf-8", errors="ignore") for fn2, _, v in _parse_proto_fields(v) if fn2 == 1), "")
            for fn, _, v in graph_fields
            if fn == 12
        ]
        if gap_input_tensor not in existing_outs:
            graph_fields.append((12, 2, _build_float_value_info(gap_input_tensor)))
            model_fields[graph_idx] = (7, 2, _encode_proto_fields(graph_fields))
            patched_bytes = _encode_proto_fields(model_fields)
        else:
            patched_bytes = onnx_bytes

        return patched_bytes, fc_weights, gap_input_tensor
    except Exception:
        return onnx_bytes, None, None


def compute_cam_overlay(
    rgb: np.ndarray,
    feature_map_chw: np.ndarray,
    fc_weights: np.ndarray,
    class_idx: int,
    alpha: float = 0.42,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute exact GAP-weighted Class Activation Map (CAM / Grad-CAM equivalent) heatmap overlay."""
    if feature_map_chw.ndim == 4:
        feat = feature_map_chw[0]
    else:
        feat = feature_map_chw

    c, h, w = feat.shape
    if fc_weights.shape[1] != c:
        if fc_weights.shape[0] == c:
            weights_vec = fc_weights[:, class_idx]
        else:
            raise ValueError(f"CAM channel mismatch: feat C={c}, weights shape={fc_weights.shape}")
    else:
        weights_vec = fc_weights[class_idx]

    cam = np.tensordot(weights_vec.astype(np.float32), feat.astype(np.float32), axes=(0, 0))
    cam = np.maximum(cam, 0.0)
    cam_max = float(np.max(cam))
    if cam_max > 1e-8:
        cam = cam / cam_max

    orig_h, orig_w = rgb.shape[:2]
    cam_resized = cv2.resize(cam, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)
    heatmap_u8 = np.uint8(255 * cam_resized)
    heatmap_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    blended = cv2.addWeighted(heatmap_rgb, alpha, rgb.astype(np.uint8), 1.0 - alpha, 0.0)

    # Mark peak activation location cleanly
    peak_y, peak_x = np.unravel_index(int(np.argmax(cam_resized)), cam_resized.shape)
    cv2.circle(blended, (int(peak_x), int(peak_y)), max(6, min(orig_h, orig_w) // 28), (255, 255, 255), 2)

    high_focus_pct = float(np.mean(cam_resized >= 0.55) * 100.0)
    meta = {
        "feature_shape": [int(c), int(h), int(w)],
        "peak_xy": [int(peak_x), int(peak_y)],
        "high_focus_pct": round(high_focus_pct, 2),
        "method": "Exact ONNX Pre-GAP Class Activation Map (CAM)",
    }
    return blended, cam_resized, meta
