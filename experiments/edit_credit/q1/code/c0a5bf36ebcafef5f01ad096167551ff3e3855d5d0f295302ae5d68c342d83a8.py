import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(x_ptr, w_ptr, out_ptr, HW, TOTAL, CHANNELS: tl.constexpr):
    # Fixed grid of 256 programs, each loops over its share of (n, hw) pairs
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    w = tl.load(w_ptr)

    for idx in range(pid, TOTAL, num_progs):
        n = idx // HW
        hw = idx % HW
        c_idx = tl.arange(0, CHANNELS)
        # x offset: n * C * HW + c * HW + hw
        x_vals = tl.load(x_ptr + n * CHANNELS * HW + c_idx * HW + hw)
        y = tl.where(x_vals > 0, x_vals, w * x_vals)
        norm = tl.sqrt(tl.sum(y * y, axis=0))
        result = y / norm
        tl.store(out_ptr + n * CHANNELS * HW + c_idx * HW + hw, result)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu_weight = nn.Parameter(torch.full((num_parameters,), init, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        HW = H * W
        TOTAL = N * HW
        grid = (256,)
        _prelu_normalize_kernel[grid](x, self.prelu_weight, out, HW, TOTAL, CHANNELS=C)
        return out
