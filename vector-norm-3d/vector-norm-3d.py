import numpy as np

def vector_norm_3d(v: list) -> float | np.ndarray:
    """
    Returns a float or a NumPy array.
    """
    # Write code here
    v = np.asarray(v, dtype=np.float32)
    return np.sum(v**2, axis=-1)** 0.5