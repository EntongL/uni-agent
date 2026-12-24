import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(
    x_ptr, out_ptr,
    N, H, W,
    sh0, sh1,
    condition,
    BN: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr,
):
    pn = tl.program_id(0)
    ph = tl.program_id(1)
    pw = tl.program_id(2)

    offs_n = pn * BN + tl.arange(0, BN)
    offs_h = ph * BH + tl.arange(0, BH)
    offs_w = pw * BW + tl.arange(0, BW)

    # where(x > cond, x, cond) then roll(x, shifts=(sh0, sh1), dims=(0, 1)):
    #   out[n, h, w] = x[(n - sh0) % N, (h - sh1) % H, w]
    in_n = (offs_n - sh0) % N
    in_h = (offs_h - sh1) % H

    # contiguous row-major gather; only the row index wraps
    src = in_n[:, None, None] * (H * W) + in_h[None, :, None] * W + offs_w[None, None, :]
    dst = offs_n[:, None, None] * (H * W) + offs_h[None, :, None] * W + offs_w[None, None, :]

    x = tl.load(x_ptr + src)
    y = tl.where(x > condition, x, condition)
    tl.store(out_ptr + dst, y)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        out = torch.empty_like(x)
        N, H, W = x.shape
        BN = 1
        BH = 8
        BW = 256
        grid = (triton.cdiv(N, BN), triton.cdiv(H, BH), triton.cdiv(W, BW))
        cond = self.condition_tensor.item()
        sh0 = int(self.shift[0]) % N
        sh1 = int(self.shift[1]) % H
        _where_roll_kernel[grid](
            x, out, N, H, W, sh0, sh1, cond,
            BN=BN, BH=BH, BW=BW,
        )
        return out
