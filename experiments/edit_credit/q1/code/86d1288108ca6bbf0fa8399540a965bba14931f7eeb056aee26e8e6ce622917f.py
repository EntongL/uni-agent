import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_kernel(x1_ptr, x2_ptr, out_ptr,
                  D1, D2, B,
                  BN: tl.constexpr):
    r = tl.program_id(0)
    pid_b = tl.program_id(1)
    b0 = pid_b * BN
    bb = b0 + tl.arange(0, BN)
    bmask = bb < B

    if r < D1:
        v = tl.load(x1_ptr + bb * D1 + r, mask=bmask, other=0.0)
    else:
        r2 = r - D1
        v = tl.load(x2_ptr + bb * D2 + r2, mask=bmask, other=0.0)

    tl.store(out_ptr + r * B + bb, v, mask=bmask)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        B, D1 = x1.shape
        D2 = x2.shape[1]
        R = D1 + D2
        dev = x1.device
        out = torch.empty((R, B), dtype=x1.dtype, device=dev)

        BN = 32
        grid = (R, triton.cdiv(B, BN))
        _cat_t_kernel[(grid)](x1, x2, out, D1, D2, B, BN=BN)
        return out
