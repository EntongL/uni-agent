import torch
import torch.nn as nn


# torch.round is round-half-to-even (banker's rounding) == numpy.round == rint
# for every finite value.  We compute the operator's own rounding in torch,
# which matches the reference bit-for-bit and preserves dtype, shape, sign and
# non-finite handling exactly.
def _round_op(x):
    return torch.round(x)


class ModelNew(nn.Module):
    def __init__(self, input_shape=None):
        super().__init__()

    def forward(self, x):
        return _round_op(x)
