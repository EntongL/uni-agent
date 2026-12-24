import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_max_kernel(x_ptr, out_ptr, C, W, BLOCK: tl.constexpr):
    # Each program handles one (batch, spatial) position. Reduce over C (dim 1).
    # x layout: [B, C, H, W]; out layout: [B, H, W].
    pos = tl.program_id(0)  # over B*H*W
    base = x_ptr + pos * C
    acc = float('-inf')
    for off in range(0, C, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < C
        vals = tl.load(base + idx, mask=mask, other=float('-inf'))
        lv = tl.log2(vals)
        acc = tl.maximum(acc, tl.max(lv))
    tl.store(out_ptr + pos, acc)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        B, C, H, W = shape
        out = torch.empty((B, H, W), device=x.device, dtype=x.dtype)
        _log2_max_kernel[(B * H * W,)](x, out, C, H * W, BLOCK=1024)
        return out
