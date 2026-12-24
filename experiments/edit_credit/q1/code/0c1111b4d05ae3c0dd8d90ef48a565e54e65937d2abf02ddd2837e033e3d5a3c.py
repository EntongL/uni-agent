import torch
import torch.nn as nn
import triton
import triton.language as tl


# PReLU(x, w) elementwise, per-channel scalar weight. Output keeps x's shape.
@triton.jit
def _prelu_kernel(x_ptr, w_ptr, out_ptr, C, TILE: tl.constexpr):
    p = tl.program_id(0)
    blk = tl.arange(0, TILE)
    e = p * TILE + blk
    m = e < C
    c = (e % C).to(tl.int64)
    x = tl.load(x_ptr + e, mask=m, other=0.0)
    w = tl.load(w_ptr + c, mask=m, other=0.0)
    r = tl.where(x > 0, x, w * x)
    tl.store(out_ptr + e, r, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        C = x.shape[1]
        N = x.numel()
        out = torch.empty_like(x)
        TILE = 1024
        nprog = (N + TILE - 1) // TILE
        if nprog > 65535:
            nprog = 65535
        _prelu_kernel[(nprog,)](x, self.prelu.weight, out, C, TILE=TILE)
        return out
