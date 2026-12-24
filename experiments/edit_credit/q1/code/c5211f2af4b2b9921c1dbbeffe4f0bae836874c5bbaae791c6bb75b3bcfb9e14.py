import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh(x):
    # tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
    e = tl.exp(2.0 * x)
    return (e - 1.0) / (e + 1.0)


@triton.jit
def _argmax_tanh_kernel(x_ptr, out_ptr,
                        B, H, W,
                        BLOCK_W: tl.constexpr):
    # x: (B, 1, H, W) contiguous.
    # Reference: argmax(x, dim=1, keepdim=True) -> (B,1,H,W) of index 0, then tanh.
    # For each (b,h) we reduce over the reduction axis (dim=1, a single entry,
    # index 0) to obtain the argmax index, then apply tanh and broadcast over W.
    b = tl.program_id(0)
    h = tl.program_id(1)

    base = x_ptr + b * H * W + h * W
    out_base = out_ptr + b * H * W + h * W

    offs = tl.arange(0, BLOCK_W)
    mask = offs < W

    # load the row; the reduction axis (dim=1) has one element at index 0
    vals = tl.load(base + offs, mask=mask, other=float('-inf'))
    best_val = tl.max(vals, axis=0)
    best_idx = tl.argmax(vals, axis=0)  # argmax index along the reduction axis
    res = _tanh(best_idx.to(tl.float32))  # tanh of the argmax index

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
