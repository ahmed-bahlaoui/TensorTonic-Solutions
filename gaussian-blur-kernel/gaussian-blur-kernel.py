import math
import numpy as np

def gaussian_kernel(size: int, sigma: float) -> list:
    """
    Returns a square two-dimensional list.
    """
    # Write code here
    def gaussian(x,y, sigma):
        return math.exp(- (x**2 + y**2) / (2* sigma**2) )


    G = [[gaussian(i - math.floor(size / 2), j - math.floor(size / 2), sigma) for i in range(size)] for j in range(size)]

    G = np.asarray(G, dtype=np.float32)
    return G / np.sum(G)
    
    

    return G