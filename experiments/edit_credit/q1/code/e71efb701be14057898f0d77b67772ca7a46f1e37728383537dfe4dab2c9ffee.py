import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(X, Out, B, C, H, W, dim, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # output shape after max along dim: (I, J, K) where dims other than dim
    # x is (B, C, H, W). dim in {0,1,2,3}
    if dim == 2:
        # max over H -> result (B, C, W); einsum ijk->kj over (B,C,W): i=B,j=C,k=W -> out (W, C)
        w = pid % W
        c = pid // W
        # load column of H for (c, w)
        offs = tl.arange(0, BLOCK)
        xptr = X + c * H * W + w + offs * W
        mask = offs < H
        vals = tl.load(xptr, mask=mask, other=float('-inf'))
        res = tl.max(vals, axis=0)
        # out (k=W, j=C) index: out[w, c]
        tl.store(Out + w * C + c, res)
    else:
        # generic fallback handled by torch path (not expected)
        pass


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        B, C, H, W = x.shape
        dim = self.dim
        if dim == 2:
            out = torch.empty((W, C), device=x.device, dtype=x.dtype)
            BLOCK = triton.next_power_of_2(H)
            grid = (W * C,)
            _max_einsum_kernel[(grid,)](x, out, B, C, H, W, dim, BLOCK=BLOCK)
            return out
        else:
            xm = torch.max(x, dim=dim)[0]
            # einsum ijk->kj
            a, b, c = xm.shape
            return xm.permute(2, 1, 0).reshape(c, b)
