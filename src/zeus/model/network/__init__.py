"""The torch modules of the Zeus model.

Two encoders, `cnn` and `musvit`, in front of one attention decoder. The
module and attribute names are load-bearing: they are the keys of the state
dict that snapshots store in `weights.pt`, and every snapshot is loaded by
them. Do not rename an attribute that holds parameters without converting the
keys.
"""

from .build_network import build_network
from .zeus_network import ZeusNetwork

__all__ = ["ZeusNetwork", "build_network"]
