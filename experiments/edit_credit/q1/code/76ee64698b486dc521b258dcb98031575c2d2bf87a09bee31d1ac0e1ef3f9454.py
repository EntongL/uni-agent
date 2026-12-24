import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ps_bucketize_kernel(
    X_ptr, OUT_ptr, B_ptr,
    B_size, C, H, W, r, r2,
    H_out, W_out,
    NB,
    BLOCK_SIZE: tl.constexpr,
    NB_POW2: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)

    HW_out = H_out * W_out
    C_HW_out = C * HW_out

    b_idx = offs // C_HW_out
    rem = offs % C_HW_out
    c_idx = rem // HW_out
    rem2 = rem % HW_out
    h_out = rem2 // W_out
    w_out = rem2 % W_out

    h_in = h_out // r
    ri = h_out % r
    w_in = w_out // r
    rj = w_out % r

    in_ch = c_idx * r2 + ri * r + rj
    in_flat = b_idx * (C * r2) * H * W + in_ch * H * W + h_in * W + w_in

    x_val = tl.load(X_ptr + in_flat)

    b_offs = tl.arange(0, NB_POW2)
    b_mask = b_offs < NB
    b_vals = tl.load(B_ptr + b_offs, mask=b_mask, other=float('inf'))

    # bucketize right=False: count of boundaries strictly less than x
    cnt = tl.sum((x_val[:, None] > b_vals[None, :]).to(tl.int32), axis=1)

    tl.store(OUT_ptr + offs, cnt.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, upscale_factor, boundaries):
        super().__init__()
        self.r = upscale_factor
        self.r2 = upscale_factor * upscale_factor
        self.boundaries = nn.Parameter(torch.tensor(boundaries, dtype=torch.float32), requires_grad=False)

    def forward(self, x):
        B, Cin, H, W = x.shape
        r = self.r
        C = Cin // (r * r)
        H_out = H * r
        W_out = W * r
        NB = self.boundaries.shape[0]
        NB_POW2 = triton.next_power_of_2(NB)

        out = torch.empty((B, C, H_out, W_out), dtype=torch.int64, device=x.device)

        total = B * C * H_out * W_out
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _ps_bucketize_kernel[grid](
            x, out, self.boundaries,
            B, C, H, W, r, r * r,
            H_out, W_out,
            NB,
            BLOCK_SIZE=BLOCK_SIZE,
            NB_POW2=NB_POW2,
        )
        return out
