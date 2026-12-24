import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_tanh_kernel(x_ptr, out_ptr, width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * width
    best_val = tl.full([1], float('-inf'), dtype=tl.float32)
    best_idx = tl.zeros([1], dtype=tl.int32)
    for start in range(0, width, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < width
        vals = tl.load(base + offs, mask=mask, other=float('-inf'))
        # find max within block
        block_max = tl.max(vals)
        # argmax: index of first max
        eq = (vals == block_max) & mask
        # first true index
        first_idx = tl.min(tl.where(eq, offs, width))
        if block_max > best_val:
            best_val = block_max
            best_idx = first_idx
    # tanh of argmax index
    result = tl.math.tanh(best_idx.to(tl.float32))
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        width = shape[-1]
        # flatten leading dims
        flat = x.reshape(-1, width)
        rows = flat.shape[0]
        out = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
        BLOCK = 256
        grid = (rows,)
        _argmax_tanh_kernel[grid](flat, out, width, BLOCK=BLOCK)
        # reshape to match reference: argmax dim=1 keepdim on (B,1,H,W)
        # reference: x is (B,1,H,W), argmax dim=1 -> (B,1,1,W)
        # our flat rows = B*1*H = B*H, width = W
        # result per row is scalar; reshape to (B,1,1,W)
        result = out.reshape(shape[0], 1, 1, width)
        return result
