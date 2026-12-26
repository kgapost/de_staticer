"""Write the live network to plugin/network.bin, which is built into the plugin.

    python plugin/export_weights.py

Run it again after every new training, then build the plugin again.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import neural

numbers = [v.numpy().astype("<f4").ravel() for v in neural.load("live").state_dict().values()]
np.concatenate(numbers).tofile(HERE / "network.bin")
print(f"Wrote {sum(map(len, numbers))} numbers to {HERE / 'network.bin'}")
