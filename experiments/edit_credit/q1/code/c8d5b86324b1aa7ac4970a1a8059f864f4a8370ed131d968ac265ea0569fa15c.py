import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs_avgpool1d_kernel(
    x_ptr, out_ptr,
    B, C, L, out_len,
    HALF,
    KC: tl.constexpr, SC: tl.constexpr,
    BL: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    out_idx = tl.program_id(1)

    c = pid_bc % C
    b = pid_bc // C
    base = (b * C + c) * L

    offs_l = tl.arange(0, BL)
    mask_b = offs_l < B

    cnt_total = tl.zeros((BL,), tl.int32)
    acc = tl.zeros((BL,), tl.float32)
    for j in tl.static_range(KC):
        pos = out_idx * SC + (KC - 1) * c - (SC - 1) * b + j * SC
        valid_j = (pos >= 0) & (pos < L)
        cnt = tl.sum(mask_b.to(tl.int32), 0)
        cnt_total += tl.where(valid_j, cnt, 0)
        src = x_ptr + base + pos
        v = tl.load(src + offs_l, mask=mask_b, other=0.0).to(tl.float32)
        hv = tl.where(tl.abs(v) > HALF, v, 0.0)
        acc += tl.where(valid_j, hv, 0.0)

    denom = cnt_total.to(tl.float32)
    res = acc / tl.where(denom > 0, denom, 1.0)

    obase = out_ptr + (pid_bc * out_len + out_idx)
    tl.store(obase + offs_l, res, mask=mask_b)


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.lambd = float(hardshrink_lambda)
        self.K = int(kernel_size)
        self.S = int(stride)
        self.HALF = float(abs(self.lambd))

    def forward(self, x):
        B, C, L = x.shape
        K = self.K
        S = self.S
        out_len = (L - K) // S + 1
        out = torch.empty((B, C, out_len), device=x.device, dtype=x.dtype)

        BL = 64
        HALF = self.HALF

        grid = (B * C, out_len)
        _hs_avgpool1d_kernel[grid](
            x, out,
            B, C, L, out_len,
            HALF,
            K, S,
            BL,
        )
        return out
