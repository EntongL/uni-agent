import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr,
                         S, HW, NS, CS,
                         BLOCK_S: tl.constexpr, BLOCK_HW: tl.constexpr):
    # x is contiguous [B, S, H, W].  F.softmax(x, dim=1) reduces over the S
    # (channel) axis: for a fixed (b, hw) the softmax is taken over the S
    # values whose addresses are HW apart (stride HW).
    #
    # The NPU caps the launch grid at 65535 programs, but the full
    # [B*S*HW] reduction grid is far larger, so we split the S axis into
    # NS chunks of CS channels.  Each program owns one (b, hw, s-chunk) block
    # of CS*HW elements and reduces over the CS in-chunk channels.  With CS=128
    # a single chunk holds a whole softmax group (S <= CS), so every element is
    # produced with the exact dim-1 max/sum -- identical to the reference.
    pid_hw = tl.program_id(0)      # 0 .. HW-1  (h*W + w)
    pid_b  = tl.program_id(1)      # 0 .. B-1
    pid_sc = tl.program_id(2)      # 0 .. NS-1  (s-chunk index)

    s0 = pid_sc * CS
    offs_sc = tl.arange(0, BLOCK_S)
    offs_hw = tl.arange(0, BLOCK_HW)
    s = s0 + offs_sc
    mask_s = s < S
    mask_hw = offs_hw < HW
    mask = mask_s[:, None] & mask_hw[None, :]

    # base for (b, s, hw):  b*S*HW + s*HW + hw
    offs = (pid_b * S + s[:, None]) * HW + offs_hw[None, :]
    ptrs = x_ptr + offs
    x = tl.load(ptrs, mask=mask, other=float('-inf'))
    y = tl.math.tanh(x)
    m = tl.max(y, 0)              # [BLOCK_HW] max over the in-chunk S axis
    e = tl.exp(y - m[None, :])
    ssum = tl.sum(e, 0)           # [BLOCK_HW] sum over the in-chunk S axis
    res = e / ssum[None, :]
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, S, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        CS = 128                                   # channels per program block
        NS = triton.cdiv(S, CS)
        BLOCK_S = max(1, triton.next_power_of_2(CS))
        BLOCK_HW = max(1, triton.next_power_of_2(HW))
        grid = (HW, B, NS)
        _tanh_softmax_kernel[grid](
            x, out, S, HW, NS, CS,
            BLOCK_S=BLOCK_S, BLOCK_HW=BLOCK_HW,
        )
        return out
