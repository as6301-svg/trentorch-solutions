import numpy as np
from numpy.typing import ArrayLike


def solve(x: ArrayLike) -> np.ndarray:
    """
    Compute the logistic sigmoid sigmoid(x)=1/(1+e^-x) for an array of real logits **without
    overflow** for large positive or negative inputs.

    Returns:
        A float NumPy array of the same shape with values in [0, 1].
    """
    x = np.asarray(x, dtype = float)
    return 1/(1 + np.exp(-x))
    pass
