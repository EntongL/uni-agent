import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_rsqrt_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    PH, PW,
    HR, WR,
    EPS,
    BLOCK_WR: tl.constexpr,
):
    pid = tl.program_id(0)
    CPJPW = C * PH * PW
    b = pid // CPJPW
    rem = pid % CPJPW
    c = rem // (PH * PW)
    rem2 = rem % (PH * PW)
    i = rem2 // PW
    j = rem2 % PW

    # x is (B, C, H, W) contiguous
    # x[b, c, row, col] at offset ((b*C + c)*H + row)*W + col
    base_offset = ((b * C + c) * H) * W

    offs = tl.arange(0, BLOCK_WR)
    mask = offs < WR

    acc = tl.zeros((BLOCK_WR,), dtype=x_ptr.dtype.element_ty)
    for r in range(HR):
        row = r * PH + i
        col_offsets = j + offs * PW
        ptrs = x_ptr + base_offset + row * W + col_offsets
        vals = tl.load(ptrs, mask=mask, other=0.0)
        acc += vals * vals

    total = tl.sum(acc, axis=0)
    result = tl.rsqrt(total + EPS)

    # out shape (B, C*PH*PW, 1), element [b, c*PH*PW+i*PW+j, 0]
    out_idx = b * CPJPW + (c * PH * PW + i * PW + j)
    tl.store(out_ptr + out_idx, result)


class ModelNew(nn.Module):
    def __init__(self, patch_size):
        super().__init__()
        self.patch_size = patch_size

    def forward(self, x):
        B, C, H, W = x.shape
        PH, PW = self.patch_size
        HR = H // PH
        WR = W // PW
        EPS = 1e-8

        out_shape = (B, C * PH * PW, 1)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        BLOCK_WR = triton.next_power_of_2(WR)

        total_progs = B * C * PH * PW
        _unfold_rsqrt_kernel[(total_progs,)](
            x, out,
            B, C, H, W,
            PH, PW,
            HR, WR,
            EPS,
            BLOCK_WR=BLOCK_WR,
        )
        return out
