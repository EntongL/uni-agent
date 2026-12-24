import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _padflip_kernel(x_ptr, out_ptr,
                    B, C, H, W,
                    H4, W4,
                    BLOCK_SIZE: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)
    pid_w = tl.program_id(2)

    # r indexes (b, i) combined: b = r // H4, i = r % H4
    pid_b = pid_r // H4
    i = pid_r % H4

    offs_w = pid_w * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # output index: b=pid_b, c=pid_c, i=i, j=offs_w
    # padded index: B-1-b, c, H4-1-i, W4-1-j
    pb = B - 1 - pid_b
    ph = H4 - 1 - i
    pw = W4 - 1 - offs_w

    # input index after removing pad of 2 on each side
    sh = ph - 2
    sw = pw - 2

    valid = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W) & (offs_w < W4)

    # x is contiguous (B, C, H, W)
    x_off = ((pb * C + pid_c) * H + sh) * W + sw
    val = tl.load(x_ptr + x_off, mask=valid, other=0.0)

    # out is contiguous (B, C, H4, W4)
    o_off = ((pid_b * C + pid_c) * H4 + i) * W4 + offs_w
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
        grid = (C, B * H4, triton.cdiv(W4, BLOCK_SIZE))
        _padflip_kernel[grid](
            x, out,
            B, C, H, W, H4, W4,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
