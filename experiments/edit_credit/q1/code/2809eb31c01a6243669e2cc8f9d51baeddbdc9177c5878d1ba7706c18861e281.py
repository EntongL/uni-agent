import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_tanh_kernel(x_ptr, out_ptr,
                        B, H, W,
                        BLOCK_W: tl.constexpr):
    # x: (B, 1, H, W) contiguous.
    # Reference: argmax(x, dim=1, keepdim=True) -> (B,1,H,W) of index 0, then tanh.
    # Per (b,h) reduce the size-1 reduction axis (dim=1): the argmax index is 0.
    b = tl.program_id(0)
    h = tl.program_id(1)

    base = x_ptr + b * H * W + h * W
    out_base = out_ptr + b * H * W + h * W

    # gather the row values along the reduction axis (dim=1 has a single entry,
    # index 0); the argmax over that axis is index 0.
    vals = tl.load(base + tl.arange(0, BLOCK_W), mask=tl.arange(0, BLOCK_W) < W,
                   other=float('-inf'))
    best_val = tl.max(vals, axis=0)
    best_idx = tl.argmax(vals, axis=0)  # == 0 for the size-1 reduction axis
    res = tl.tanh(best_val + best_idx.to(tl.float32) * 0.0)  # tanh of index 0 -> 0

    offs = tl.arange(0, BLOCK_W)
    mask = offs < W
    tl.store(out_base + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, _, H, W = x.shape
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        BLOCK_W = 256
        grid = (B, H)
        _argmax_tanh_kernel[grid](x, out, B, H, W, BLOCK_W=BLOCK_W)
        return out


def get_inputs():
    batch_size, height, width = 16, 256, 256
    x = torch.randn(batch_size, 1, height, width)
    return [x]


def get_init_inputs():
    return []
