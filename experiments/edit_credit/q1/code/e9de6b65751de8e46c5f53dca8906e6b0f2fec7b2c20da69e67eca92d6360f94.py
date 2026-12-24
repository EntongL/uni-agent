import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(x_ptr, out_ptr, M, J, I):
    b = tl.program_id(0)
    j = tl.program_id(1)
    base = x_ptr + b * (I * J) + j
    res = tl.zeros((1,), tl.int1)
    for i in range(0, I):
        val = tl.load(base + i * J)
        v = tl.math.erf(val)
        res = res | (v != 0)
    tl.store(out_ptr + b * J + j, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, I, J = x.shape
        out = torch.empty((B, J), dtype=torch.bool, device=x.device)
        _erf_any_kernel[(B, J)](x, out, B, J, I)
        return out
