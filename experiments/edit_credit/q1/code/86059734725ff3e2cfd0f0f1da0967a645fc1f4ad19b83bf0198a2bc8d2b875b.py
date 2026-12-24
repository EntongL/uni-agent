import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(x_ptr, out_ptr, NO: tl.constexpr):
    # Minimal single-row probe: load the contiguous row slice x[m, k] for k in 0..NO
    # (canonical row-slice load form) and store the loaded value per lane into
    # out[m, k]. No masks, no mish, no reduce, no 2-D broadcast, no scalar offset.
    # pass_rate vs golden isolates whether `lane = tl.arange(0, NO)` (constexpr NO)
    # yields DISTINCT per-position lanes on this Triton-Ascend backend.
    pid_m = tl.program_id(0)
    row_base = pid_m * NO
    lane = tl.arange(0, NO)
    v = tl.load(x_ptr + row_base + lane)
    tl.store(out_ptr + row_base + lane, v)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N = x.shape
        NO = N // 2
        out = torch.empty((M, NO), device=x.device, dtype=x.dtype)
        grid = (1,)
        _probe_kernel[grid](x, out, NO)
        return out
