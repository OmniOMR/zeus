"""The torch modules of the Zeus model.

Two encoders, `cnn` and `musvit`, in front of one attention decoder. The
module and attribute names are those of the MuSViT comparison harness this
code was carried over from, and they are load-bearing: they are the keys of
the state dict, and `zeus import` loads the harness's checkpoints by them. Do
not rename an attribute that holds parameters without converting the keys.
"""

from .build_network import build_network
from .zeus_network import ZeusNetwork

__all__ = ["ZeusNetwork", "build_network"]
