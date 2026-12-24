import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _pixelshuffle_mean_kernel(
    X_ptr, Out_ptr,
    B, C_in, H, W, r,
    Hr, Wr,
    C_mean,  # number of channels to average over (= C_in // r^2)
    BLOCK_CN: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_ho = tl.program_id(1)
    pid_wo = tl.program_id(2)

    h_out = pid_ho
    w_out = pid_wo

    h_in = h_out // r
    w_in = w_out // r
    i_rem = h_out % r
    j_rem = w_out % r

    # base channel offset in input: i_rem * r + j_rem
    ch_base = i_rem * r + j_rem

    # We need to sum over c=0..C_mean-1: X[b, c*r^2 + ch_base, h_in, w_in]
    # input shape: (B, C_in, H, W) where C_in = C_mean * r * r
    r2 = r * r
    # flat index for X[b, ch, h_in, w_in] = ((b * C_in + ch) * H + h_in) * W + w_in
    b_base = pid_b * C_in * H * W

    # Loop over c in blocks of BLOCK_CN
    total = tl.zeros((BLOCK_CN,), dtype=X_ptr.dtype.element_ty)
    cn_offs = tl.arange(0, BLOCK_CN)
    for c_start in range(0, C_mean, BLOCK_CN):
        c_vals = c_start + cn_offs
        ch_vals = c_vals * r2 + ch_base  # shape (BLOCK_CN,)
        # flat indices
        flat_idx = b_base + (ch_vals.to(tl.int32) * H + h_in) * W + w_in
        mask = cn_offs < (C_mean - c_start)
        vals = tl.load(X_ptr + flat_idx, mask=mask)
        total += vals

    # sum over BLOCK_CN then divide by C_mean
    result = tl.sum(total, axis=0) / C_mean
    # output shape: (B, 1, Hr, Wr)
    out_idx = (pid_b * Hr + h_out) * Wr + w_out
    tl.store(Out_ptr + out_idx, result)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = upscale_factor

    def forward(self, x):
        B, C_in, H, W = x.shape
        r = self.r
        r2 = r * r
        C_mean = C_in // r2
        Hr = H * r
        Wr = W * r

        out = torch.empty((B, 1, Hr, Wr), device=x.device, dtype=x.dtype)

        # Choose BLOCK_CN to cover C_mean in one go if possible
        BLOCK_CN = triton.next_power_of_2(C_mean)

        grid = (B, Hr, Wr)
        _pixelshuffle_mean_kernel[grid](
            x, out,
            B, C_in, H, W, r,
            Hr, Wr,
            C_mean,
            BLOCK_CN=BLOCK_CN,
        )
        return out
