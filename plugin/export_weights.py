"""Write the live networks to plugin/network.bin, gentle.bin and gentler.bin, which are built into the plugin.

    python plugin/export_weights.py

Run it again after every new training, then build the plugin again.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import neural

for kind, name in (("live", "network.bin"), ("gentle_live", "gentle.bin"), ("gentler_live", "gentler.bin")):
    numbers = [v.numpy().astype("<f4").ravel() for v in neural.load(kind).state_dict().values()]
    np.concatenate(numbers).tofile(HERE / name)
    print(f"Wrote {sum(map(len, numbers))} numbers to {HERE / name}")
