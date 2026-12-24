import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _padflip_kernel(x_ptr, out_ptr, pad_val,
                    H, W,
                    H4, W4,
                    N, C,
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N * C * H4 * W4

    # linear index over padded volume (N, C, H4, W4)
    rem = offs
    j = rem % W4
    rem2 = rem // W4
    i = rem2 % H4
    rem3 = rem2 // H4
    c = rem3 % C
    b = rem3 // C

    src_b = (N - 1) - b
    src_c = (C - 1) - c
    src_i = i - 2
    src_j = j - 2

    inner = (src_i >= 0) & (src_i < H) & (src_j >= 0) & (src_j < W)
    inner = inner & mask

    lin = (((src_b * C) + src_c) * H + src_i) * W + src_j
    lin = tl.where(inner, lin, 0)

    val = tl.load(x_ptr + lin, mask=inner, other=0.0)
    val = tl.where(inner, val, pad_val)
    val = tl.where(mask, val, 0.0)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        H4 = H + 4
        W4 = W + 4
        out = torch.empty((N, C, H4, W4), dtype=x.dtype, device=x.device)
        total = N * C * H4 * W4
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _padflip_kernel[grid](x, out, self.padding_value,
                              H, W, H4, W4, N, C,
                              BLOCK_SIZE=BLOCK_SIZE)
        return out
