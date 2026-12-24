import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    mask = (base + tl.arange(0, BLOCK_SIZE)) < n
    val = tl.load(x_ptr + base + tl.arange(0, BLOCK_SIZE), mask=mask)
    f64 = val.to(tl.float64)
    inf = 1.7976931348623157e308
    neg_inf = -1.7976931348623157e308
    isinf = ((f64 == inf) | (f64 == neg_inf)).to(tl.int1)
    tl.store(out_ptr + base + tl.arange(0, BLOCK_SIZE), isinf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.reshape(-1)
        n = xf.numel()
        out = torch.empty(n, dtype=torch.bool, device=x.device)
        if n == 0:
            return out.view(x.shape)
        BS = 1024
        G = (n + BS - 1) // BS
        _isinf_kernel[(G,)](xf, out, n, BLOCK_SIZE=BS)
        return out.view(x.shape)
