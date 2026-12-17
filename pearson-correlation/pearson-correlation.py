import numpy as np

def pearson_correlation(X: list) -> np.ndarray:
    """
    Returns the correlation matrix as a NumPy array.
    """
    # Write code here
    X = np.asarray(X, dtype=np.float32)
    n, p = X.shape
    X_centered = X - np.mean(X, axis=0)
    if n < 2:
        return np.full((p, p), np.nan)
    X_centered = X - np.mean(X, axis=0)
    sample_covariance = (X_centered.T @ X_centered) / (n - 1)

    stds = np.std(X, axis=0, ddof=1)
    denom = np.outer(stds, stds)

    corr = np.full((p, p), np.nan, dtype=np.float64)
    valid = denom > 1e-12
    corr[valid] = sample_covariance[valid] / denom[valid]
    return corr
    
    
    