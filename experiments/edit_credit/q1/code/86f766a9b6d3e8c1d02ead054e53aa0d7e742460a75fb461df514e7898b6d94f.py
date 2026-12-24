import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _padflip_kernel(x_ptr, out_ptr,
                    B, C, H, W,
                    H4, W4,
                    BLOCK_SIZE: tl.constexpr):
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    # out[b, c, i, j] = padded[B-1-b, C-1-c, i, j]
    # padded[bb, cc, i, j] = x[bb, cc, i-2, j-2] if interior else pad
    # so out[b, c, i, j] = x[B-1-b, C-1-c, i-2, j-2] if interior else pad

    pb = B - 1 - (pid_bc // C)
    pc = C - 1 - (pid_bc % C)

    i = pid_h
    offs_w = pid_w * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    j = offs_w

    sh = i - 2
    sw = j - 2

    valid = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W) & (offs_w < W4)

    # x is contiguous (B, C, H, W)
    x_off = ((pb * C + pc) * H + sh) * W + sw
    val = tl.load(x_ptr + x_off, mask=valid, other=0.0)

    # out is contiguous (B, C, H4, W4); original b = pid_bc // C, c = pid_bc % C
    ob = pid_bc // C
    oc = pid_bc % C
    o_off = ((ob * C + oc) * H4 + i) * W4 + offs_w
    tl.store(out_ptr + o_off, val, mask=offs_w < W4)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = float(padding_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        H4 = H + 4
        W4 = W + 4
        out = torch.full((B, C, H4, W4), self.padding_value,
                         dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 64
        grid = (B * C, H4, triton.cdiv(W4, BLOCK_SIZE))
        _padflip_kernel[grid](
            x, out,
            B, C, H, W, H4, W4,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
