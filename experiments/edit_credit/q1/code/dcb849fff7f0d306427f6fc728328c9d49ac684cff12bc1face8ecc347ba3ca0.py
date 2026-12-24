import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_max_kernel(x_ptr, out_ptr, W, BLOCK: tl.constexpr):
    # Each program handles one batch row. W = C*H*W elements per batch row.
    row = tl.program_id(0)
    base = x_ptr + row * W
    acc = float('-inf')
    for off in range(0, W, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < W
        vals = tl.load(base + idx, mask=mask, other=float('-inf'))
        lv = tl.log2(vals)
        acc = tl.maximum(acc, tl.max(lv))
    tl.store(out_ptr + row, acc)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        B = shape[0]
        W = x.numel() // B
        out = torch.empty(B, device=x.device, dtype=x.dtype)
        _log2_max_kernel[(B,)](x, out, W, BLOCK=1024)
        return out
