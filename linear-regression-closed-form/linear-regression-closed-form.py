import numpy as np

def linear_regression_closed_form(X: list, y: list) -> list:
    """
    Returns the optimal weight vector as a list.
    """
    # Write code here
    X = np.asarray(X, dtype = np.float32)
    y = np.asarray(y, dtype=np.float32)

    w = np.linalg.inv(X.T@X) @ X.T @ y
    return w