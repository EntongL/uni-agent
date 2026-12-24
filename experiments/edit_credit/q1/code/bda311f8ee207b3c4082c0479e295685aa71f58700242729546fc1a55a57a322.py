import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_stride128_kernel(x_ptr, out_ptr, H, W, BLOCK_SIZE: tl.constexpr):
    # Diagnostic: softmax over a 128-aligned-stride window. flat = 128k + e,
    # b = flat // H, w = flat % W, addr = W * (128k + b) + w.
    k = tl.program_id(0)
    e = tl.arange(0, BLOCK_SIZE)
    flat = 128 * k + e
    b = flat // H
    w = flat % W
    addr = W * (128 * k + b) + w
    x = tl.load(x_ptr + addr).to(tl.float32)
    m = tl.max(x, axis=0)
    s = tl.sum(tl.exp(x - m), axis=0)
    p = tl.exp(x - m) / s
    tl.store(out_ptr + flat, tl.cos(p))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        B, H, W = x.shape
        Nk = x.numel() // 128
        _diag_stride128_kernel[(Nk,)](x, out, H, W, BLOCK_SIZE=128)
        return out
