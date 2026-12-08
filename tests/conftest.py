import os
import sys

import matplotlib

matplotlib.use("Agg")  # the alignment functions draw diagnostic figures

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
