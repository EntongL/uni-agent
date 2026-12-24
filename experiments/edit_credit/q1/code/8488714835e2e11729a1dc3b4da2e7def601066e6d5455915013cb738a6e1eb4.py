import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_sum_kernel(X, Out,
                    RN,  # number of rows (batch)
                    CN,  # number of columns (in_features)
                    BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    # Each program handles one row, summing all columns
    col_offsets = tl.arange(0, BLOCK_SIZE)
    # Mask for columns
    mask = col_offsets < CN
    # Load in tiles if CN > BLOCK_SIZE
    total = tl.zeros([BLOCK_SIZE], dtype=X.dtype.element_ty)
    for start in tl.range(0, CN, BLOCK_SIZE):
        cols = start + col_offsets
        m = cols < CN
        vals = tl.load(X + row * CN + cols, mask=m)
        total += vals
    result = tl.sum(total, axis=0)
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
        BLOCK_SIZE = triton.next_power_of_2(CN)
        # Cap BLOCK_SIZE to avoid excessive register usage
        BLOCK_SIZE = min(BLOCK_SIZE, 1024)
        _row_sum_kernel[(RN,)](x_2d, out, RN, CN, BLOCK_SIZE=BLOCK_SIZE)
        return out
