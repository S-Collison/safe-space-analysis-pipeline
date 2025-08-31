#!/usr/bin/env python3
import sys, soundfile as sf, numpy as np
x, fs = sf.read(sys.argv[1], always_2d=True)
rms = np.sqrt(np.mean(x**2, axis=0))
print("fs =", fs, "channels =", x.shape[1])
for i, v in enumerate(rms):
  print(f"ch{i} RMS: {v:.6f}")

