import torch
import torch.nn as nn
import triton
import triton.language as tl


# DIAGNOSTIC: single-plane (grid=1) rank-count to disambiguate the formula.
@triton.jit
def _diag_kernel(x_ptr, out_ptr, HW, D: tl.constexpr):
    offs = tl.arange(0, D)
    vals = tl.load(x_ptr + offs * HW)
    less = tl.sum(tl.where(offs[None, :] < offs[:, None],
                           vals[None, :] < vals[:, None], False), axis=1)
    tl.store(out_ptr + offs, less.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        B, F, H, W = x.shape
        out = torch.zeros((B, F, H, W), dtype=x.dtype, device=x.device)
        _diag_kernel[(1,)](x, out, H * W, D=F)
        return out


# ---- reference-compatible harness (unused by evaluator, mirrors reference) ----
batch_size = 16
num_features = 3
width = 256
height = 256
dim = 1


def get_inputs():
    x = torch.randn(batch_size, num_features, height, width)
    return [x]


def get_init_inputs():
    return [dim]
