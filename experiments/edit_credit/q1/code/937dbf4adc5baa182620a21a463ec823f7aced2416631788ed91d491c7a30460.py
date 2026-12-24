import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_tan_kernel(x_ptr, out_ptr, B, C, H, W, BLOCK: tl.constexpr):
    # x shape: [B, C, H, W]; reduce min over dim=1 (C), keepdim -> [B, 1, H, W]
    total = B * H * W
    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)
    for idx in range(pid0, total, num_progs):
        b = idx // (H * W)
        hw = idx % (H * W)
        h = hw // W
        w = hw % W
        acc = tl.full([BLOCK], float('inf'), dtype=tl.float32)
        for c0 in range(0, C, BLOCK):
            c = c0 + tl.arange(0, BLOCK)
            mask = c < C
            vals = tl.load(x_ptr + (b * C + c) * H * W + h * W + w, mask=mask, other=float('inf'))
            acc = tl.minimum(acc, vals)
        m = tl.min(acc)
        s = tl.math.sin(m)
        c = tl.math.cos(m)
        result = s / c
        tl.store(out_ptr + b * H * W + h * W + w, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        grid = (256,)
        _min_tan_kernel[grid](x, out, B, C, H, W, BLOCK=128)
        return out
