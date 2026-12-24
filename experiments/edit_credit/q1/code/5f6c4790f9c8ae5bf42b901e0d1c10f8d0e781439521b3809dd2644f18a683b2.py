import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (torch-verified semantics):
#   out = torch.repeat_interleave(relu(x), 2, dim=0)   with x shape (M, N)
#   out shape (2M, N)
#   out[o][c] = relu(x[o // 2][c])
# Each program handles ONE output row o, looping over its N columns.
@triton.jit
def _relu_rep_interleave_kernel(
    x_ptr,
    out_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    o = tl.program_id(0)            # output row in [0, 2M)
    src = o // 2                    # source row index
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    vals = tl.maximum(tl.load(x_ptr + src * N + offs, mask=mask), 0.0)
    tl.store(out_ptr + o * N + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M * 2, N), dtype=x.dtype, device=x.device)
        _relu_rep_interleave_kernel[(M * 2,)](x, out, N, BLOCK_SIZE=N)
        return out
