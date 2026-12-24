import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_c_kernel(x_ptr, out_ptr, HW, C, N, BLOCK_P: tl.constexpr):
    # x is contiguous (B, C, HW).  Each program handles BLOCK_P consecutive
    # (b, hw) positions (flattened) and computes argmax over the C channels of
    # silu(x) for each.
    pid = tl.program_id(0)
    base_p = pid * BLOCK_P
    pos = base_p + tl.arange(0, BLOCK_P)
    mask_p = pos < N
    b = pos // HW
    hw = pos % HW

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    # gather x[b, c, hw] = b*C*HW + c*HW + hw   for each (pos, c)
    # load as 2D: rows = positions, cols = channels
    idx = (b * C * HW)[:, None] + offs_c[None, :] * HW + hw[:, None]
    mask = mask_p[:, None] & mask_c[None, :]
    x = tl.load(x_ptr + idx, mask=mask, other=float("-inf")).to(tl.float32)
    sig = tl.sigmoid(x)
    s = x * sig
    s = tl.where(mask, s, float("-inf"))
    best = tl.argmax(s, 1)
    tl.store(out_ptr + pos, best, mask=mask_p)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        N = B * HW
        out = torch.empty((N,), dtype=torch.int64, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_P = 8
        grid = (triton.cdiv(N, BLOCK_P),)
        _silu_argmax_c_kernel[grid](x, out, HW, C, N, BLOCK_P=BLOCK_P, BLOCK_C=BLOCK_C)
        return out
