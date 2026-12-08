"""Static lookup-table and distribution helpers for Keras 3 + JAX layers."""
from __future__ import annotations

import keras
import numpy as np


def add_static_table(layer: keras.layers.Layer, name: str, arr, dtype: str):
    """Register a large frozen lookup table as a non-trainable ``keras.Variable``.

    Uses ``initializer="zeros"`` + ``assign()`` so Keras allocates the sharded
    device variable directly without capturing multi-GB arrays in MLIR/XLA or
    JIT-compiling a Python closure (which fails on Python 3.13 / older Keras).
    """
    if dtype == "bfloat16":
        try:
            import ml_dtypes
            arr_np = np.asarray(arr, dtype=ml_dtypes.bfloat16)
        except ImportError:
            arr_np = np.asarray(arr, dtype=np.float32)
    else:
        arr_np = np.asarray(arr, dtype=dtype)
    w = layer.add_weight(
        name=name,
        shape=arr_np.shape,
        dtype=dtype,
        initializer="zeros",
        trainable=False,
    )
    w.assign(keras.ops.convert_to_tensor(arr_np, dtype=dtype))
    return w


class _TrainableOnlySerializationMixin:
    """Save/load only trainable own variables; static tables are reloaded from disk."""

    def save_own_variables(self, store):
        for i, v in enumerate(self._trainable_variables):
            store[str(i)] = v.numpy()

    def load_own_variables(self, store):
        if len(store.keys()) != len(self._trainable_variables):
            raise ValueError(
                f"Layer '{self.name}' expected {len(self._trainable_variables)} trainable "
                f"variables, but checkpoint contains {len(store.keys())}."
            )
        for i, v in enumerate(self._trainable_variables):
            v.assign(store[str(i)])


def to_replicated_tensor(arr, dtype: str):
    """Convert array to tensor replicated across the active Keras DeviceMesh (if any)."""
    t = keras.ops.convert_to_tensor(arr, dtype=dtype)
    dist = keras.distribution.distribution()
    if dist is not None and hasattr(dist, "device_mesh") and dist.device_mesh is not None:
        layout = keras.distribution.TensorLayout(
            axes=(None,) * len(t.shape), device_mesh=dist.device_mesh
        )
        t = keras.distribution.distribute_tensor(t, layout)
    return t
