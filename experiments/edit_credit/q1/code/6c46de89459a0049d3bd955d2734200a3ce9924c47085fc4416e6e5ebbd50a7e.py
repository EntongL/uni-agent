import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_sum_kernel(X, Out,
                    CN,
                    BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < CN
    # Load the entire row in one go (CN=1024, BLOCK_SIZE=1024)
    vals = tl.load(X + row * CN + col_offsets, mask=mask, other=0.0)
    result = tl.sum(vals, axis=0)
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x_2d = x.view(x.size(0), -1)
        RN = x_2d.size(0)
        CN = x_2d.size(1)
        out = torch.empty(RN, device=x.device, dtype=x.dtype)
        _row_sum_kernel[(RN,)](x_2d, out, CN, BLOCK_SIZE=1024)
        return out
