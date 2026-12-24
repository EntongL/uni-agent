import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(in_ptr, out_ptr, W, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < W * W
    # in_ptr: float32 reinterpretation of complex64, element-major [re,im] pairs
    re = tl.load(in_ptr + 2 * offs, mask=mask)
    im = tl.load(in_ptr + 2 * offs + 1, mask=mask)
    e = tl.exp(re)
    c = tl.cos(im)
    s = tl.sin(im)
    # transposed output: last (imaginary) axis fastest
    a = offs % W          # within-row index (width)
    imidx = (offs // W) % W
    reidx = offs // (W * W)
    pos_c = imidx * W + a
    pos_s = reidx * (W * W) + imidx * W + a
    tl.store(out_ptr + pos_c, e * c, mask=mask)
    tl.store(out_ptr + pos_s, e * s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        W = x.shape[-1]
        total = x.numel()
        out = torch.empty(2 * total, dtype=torch.float32, device=x.device)
        x_f32 = x.view(torch.float32)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _exp_view_as_real_kernel[grid](x_f32, out, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
