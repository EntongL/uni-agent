import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_max_kernel(x_ptr, out_ptr, N, C: tl.constexpr, HW, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for i in range(pid, N, nprog):
        row = i // HW
        col = i % HW
        base = x_ptr + row * (C * HW) + col
        acc = tl.full((BLOCK_HW,), float("-inf"), dtype=tl.float32)
        for c in tl.static_range(C):
            offs = c * HW + tl.arange(0, BLOCK_HW)
            mask = tl.arange(0, BLOCK_HW) < BLOCK_HW
            vals = tl.load(base + offs, mask=mask, other=float("-inf")).to(tl.float32)
            vals = tl.math.log2(vals)
            acc = tl.maximum(acc, vals)
        res = tl.max(acc, axis=0)
        tl.store(out_ptr + i, res)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        N = B * HW
        out = torch.empty((B, H, W), device=x.device, dtype=torch.float32)
        BLOCK_HW = triton.next_power_of_2(C)
        _log2_max_kernel[(256,)](
            x, out, N, C, HW, BLOCK_HW=BLOCK_HW, num_warps=4
        )
        return out
