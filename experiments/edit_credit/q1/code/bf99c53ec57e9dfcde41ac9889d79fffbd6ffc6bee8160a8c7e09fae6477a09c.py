import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_kernel(x_ptr, out_ptr, w_ptr, denom_ptr,
                       C, HW, B, NHB,
                       BLOCK_H: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // HW
    hw0 = (pid % HW) * BLOCK_H

    c_offs = tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    # ---- phase 1: this program's partial sum of squares over its BLOCK_H hws ----
    part = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for hw in tl.range(hw0, hw0 + BLOCK_H):
        col = (b * C * HW) + (hw * C)
        x_offs = c_offs[None, :] + col[:, None]
        x = tl.load(x_ptr + x_offs, mask=c_mask[None, :], other=0.0)
        w = tl.load(w_ptr)
        p = tl.where(x > 0, x, x * w)
        part += p * p
    part = tl.sum(part, 1)  # (BLOCK_C,)
    tl.store(denom_ptr + pid * BLOCK_C + c_offs, part, mask=c_mask)

    # ---- phase 2: reduce partials across the NHB programs sharing b ----
    #   loop bound is next_power_of_2(NHB); mask keeps every read in-bounds
    c_full = tl.arange(0, BLOCK_C)
    total = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for hw_blk in tl.range(0, NHB):
        base_p = b * (HW // BLOCK_H) + hw_blk
        offs = base_p * BLOCK_C + c_full
        total += tl.load(denom_ptr + offs, mask=c_full < C, other=0.0)
    denom = tl.sqrt(tl.sum(total, 0) + 1e-12)  # scalar

    # ---- phase 3: prelu + normalize, store ----
    for hw in tl.range(hw0, hw0 + BLOCK_H):
        col = (b * C * HW) + (hw * C)
        x_offs = c_offs[None, :] + col[:, None]
        x = tl.load(x_ptr + x_offs, mask=c_mask[None, :], other=0.0)
        w = tl.load(w_ptr)
        p = tl.where(x > 0, x, x * w)
        tl.store(out_ptr + x_offs, p / denom, mask=c_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W

        BLOCK_C = triton.next_power_of_2(max(C, 1))
        BLOCK_H = 256
        if HW % BLOCK_H != 0:
            # Fallback path: HW not a multiple of 256. Use one program per
            # (b, hw-block) only when HW divides cleanly; otherwise reduce HW
            # block size to a power of two that divides HW.
            bh = 1
            while bh * 2 <= HW and HW % (bh * 2) == 0:
                bh *= 2
            BLOCK_H = bh

        n_hb = HW // BLOCK_H
        NHB = triton.next_power_of_2(max(n_hb, 1))

        weight = self.prelu.weight.reshape(-1)
        w0 = weight[0:1].contiguous()
        denom_buf = torch.empty(B * n_hb * BLOCK_C, device=x.device, dtype=torch.float32)

        out = torch.empty_like(x)
        grid = (B * n_hb,)
        _prelu_norm_kernel[grid](
            x, out, w0, denom_buf, C, HW, B, NHB,
            BLOCK_H=BLOCK_H, BLOCK_C=BLOCK_C,
        )
        return out
