"""Writes scikit-learn's bundled digits (1797 x 64) as CSV: label, then the 64 pixels."""
import sys
import numpy as np
from sklearn.datasets import load_digits
d = load_digits()
np.savetxt(sys.argv[1], np.column_stack([d.target, d.data]), delimiter=",", fmt="%g")
print(d.data.shape)
