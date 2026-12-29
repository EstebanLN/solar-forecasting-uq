"""solar_uq — shared library for solar GHI point-forecast baselines and UQ."""

import os

# With AVX-512, the CPU library of PyTorch (oneDNN) corrupts memory in the gradient of a strided 1x1
# convolution (seen with torch 2.11 and 2.14 on a Ryzen 9800X3D). With AVX2 it does not, and every machine
# then runs the same instructions. It is read at the first operation, so importing the package is enough.
os.environ.setdefault("ONEDNN_MAX_CPU_ISA", "AVX2")
