import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_max_kernel(x_ptr, out_ptr, C, HW, TOTAL, BLOCK: tl.constexpr):
    # x layout: [B, C, H, W] contiguous; reduce over C (dim 1) -> out [B, H, W].
    # For output position pos = b*HW + hw, the C values are at pos + c*HW.
    nprog = tl.num_programs(0)
    pid = tl.program_id(0)
    for pos in range(pid, TOTAL, nprog):
        base = x_ptr + pos
        acc = tl.zeros([1], dtype=tl.float32)
        for off in range(0, C, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < C
            vals = tl.load(base + idx * HW, mask=mask, other=0.0)
            lv = tl.log2(tl.maximum(vals, 1e-30))
            lv = tl.where(mask, lv, 0.0)
            acc = tl.maximum(acc, tl.max(lv))
        tl.store(out_ptr + pos, tl.max(acc))


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        B, C, H, W = shape
        HW = H * W
        out = torch.empty((B, H, W), device=x.device, dtype=x.dtype)
        TOTAL = B * HW
        _log2_max_kernel[(128,)](x, out, C, HW, TOTAL, BLOCK=1024)
        return out
