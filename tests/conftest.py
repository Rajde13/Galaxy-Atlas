"""Local tests run on CPU only: GPU work happens on Kaggle/Colab, never on this machine.

Hiding the GPU before torch is imported also stops torch from probing the local driver.
"-1", not "": on Windows, setting a variable to "" deletes it from the real process
environment (Python's ``os.environ`` still shows ""), so CUDA would see every GPU.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
