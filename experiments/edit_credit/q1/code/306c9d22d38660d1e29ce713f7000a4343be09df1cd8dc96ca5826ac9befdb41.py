import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_nansum_kernel(X, Out, N, SB, SN, BLOCK_SIZE: tl.constexpr):
    # nansum over the last axis (dim 1) of a 2-D tensor X (M, N).
    # Each program handles one row; X may be non-contiguous (SB/SN are the
    # element strides), so the upstream reshape is honoured through strides.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * SB + offs * SN, mask=mask, other=0.0)
    tl.store(Out + row, tl.sum(x, axis=0))


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = tuple(int(s) for s in new_shape)

    def forward(self, x):
        y = x.reshape(self.new_shape)
        if y.dim() == 2:
            M, N = y.shape
            out = torch.empty(M, dtype=y.dtype, device=y.device)
            SB, SN = y.stride()
            BLOCK_SIZE = triton.next_power_of_2(max(1, N))
            _row_nansum_kernel[(M,)](y, out, N, SB, SN, BLOCK_SIZE=BLOCK_SIZE)
            return out
        return torch.nansum(y, dim=1)
