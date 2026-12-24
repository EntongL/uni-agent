import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(in_ptr, out_ptr, H, W, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    total = H * W * W
    mask = offs < total
    # complex tensor stored imaginary-fastest on NPU:
    #   flat index = ((b*H + h)*W + w)*2 + {0:re, 1:im}
    w = offs % W
    hh = (offs // W) % H
    b = offs // (H * W)
    ip = ((b * H + hh) * W + w) * 2
    re = tl.load(in_ptr + ip, mask=mask)
    im = tl.load(in_ptr + ip + 1, mask=mask)
    e = tl.exp(re)
    c = tl.cos(im)
    s = tl.sin(im)
    # output tensor stored imaginary-fastest (same as view_as_real view of complex):
    #   out flat = ((b*H + h)*W + w)*2 + {0:re, 1:im}
    op = ((b * H + hh) * W + w) * 2
    tl.store(out_ptr + op, e * c, mask=mask)
    tl.store(out_ptr + op + 1, e * s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, H, W = x.shape
        total = x.numel()
        out = torch.empty(2 * total, dtype=torch.float32, device=x.device)
        x_f32 = x.view(torch.float32)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _exp_view_as_real_kernel[grid](x_f32, out, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
