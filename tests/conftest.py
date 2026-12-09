"""Local tests run on CPU only: GPU work happens on Kaggle/Colab, never on this machine.

Hiding the GPU before torch is imported also stops torch from probing the local driver.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
