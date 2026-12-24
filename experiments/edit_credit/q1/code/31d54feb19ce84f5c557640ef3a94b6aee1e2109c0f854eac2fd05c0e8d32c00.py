import torch
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(out_ptr, N: tl.constexpr):
    tl.store(out_ptr + 0, tl.hasattr(tl, "acos").to(tl.int32))
    tl.store(out_ptr + 1, tl.hasattr(tl, "asin").to(tl.int32))
    tl.store(out_ptr + 2, tl.hasattr(tl, "atan").to(tl.int32))
    tl.store(out_ptr + 3, tl.hasattr(tl, "atan2").to(tl.int32))
    tl.store(out_ptr + 4, tl.hasattr(tl, "cos").to(tl.int32))
    tl.store(out_ptr + 5, tl.hasattr(tl, "sin").to(tl.int32))
    tl.store(out_ptr + 6, tl.hasattr(tl, "exp").to(tl.int32))
    tl.store(out_ptr + 7, tl.hasattr(tl, "log").to(tl.int32))
    tl.store(out_ptr + 8, tl.hasattr(tl, "log2").to(tl.int32))
    tl.store(out_ptr + 9, tl.hasattr(tl, "exp2").to(tl.int32))
    tl.store(out_ptr + 10, tl.hasattr(tl, "rsqrt").to(tl.int32))
    tl.store(out_ptr + 11, tl.hasattr(tl, "erf").to(tl.int32))
    tl.store(out_ptr + 12, tl.hasattr(tl, "tanh").to(tl.int32))
    tl.store(out_ptr + 13, tl.hasattr(tl, "sqrt").to(tl.int32))
    tl.store(out_ptr + 14, tl.hasattr(tl, "abs").to(tl.int32))
    tl.store(out_ptr + 15, tl.hasattr(tl, "maximum").to(tl.int32))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        diag = torch.zeros(16, dtype=torch.int32, device=x.device)
        _diag_kernel[(1,)](diag, N=16)
        x = torch.acos(x)
        return torch.maximum(x, torch.tensor(0.0))
