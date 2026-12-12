"""Same-user in-batch negative mask (pure NumPy backend check, no JAX/TF init)."""
import os

os.environ.setdefault("KERAS_BACKEND", "numpy")

import numpy as np


def test_same_user_in_batch_mask_shape_and_blocks():
    from hstu_rec.losses import _same_user_in_batch_mask

    targets = np.zeros((3, 2), dtype=np.int32)
    m = np.asarray(_same_user_in_batch_mask(targets, num_sampled=4))
    assert m.shape == (6, 7)
    assert not m[:, :4].any()  # uniform negatives never masked
    expected = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]], dtype=bool)
    assert (m[:, 4:] == expected).all()
