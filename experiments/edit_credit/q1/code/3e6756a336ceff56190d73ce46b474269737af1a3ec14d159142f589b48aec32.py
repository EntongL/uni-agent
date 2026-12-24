import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    x_ptr, out_ptr,
    total,
    H, W,
    H_out, W_out,
    pad_t, pad_l,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # out flattened (N, C, H_out, W_out): index = ((b*C + c) * H_out + ho) * W_out + wo
    t = offs // W_out
    wo = offs - t * W_out
    t2 = t // H_out
    ho = t - t2 * H_out

    hi = ho - pad_t
    wi = wo - pad_l

    in_bounds = (hi >= 0) & (hi < H) & (wi >= 0) & (wi < W)

    # x flattened (N, C, H, W): index = (t2 * H + hi) * W + wi
    x_off = (t2 * H + hi) * W + wi

    # Load as int32 (same 4-byte width as fp32) and extract the IEEE sign bit.
    # sign-bit trick avoids flushing denormal magnitudes that the NPU would zero.
    x_int = tl.load(x_ptr + x_off, mask=mask & in_bounds, other=0).to(tl.int32)
    is_neg = (x_int & 0x80000000) != 0
    # pad / out-of-bounds lanes: other=0 -> positive, so they yield +0.0 == torch sign(0)=0.0
    res = tl.where(is_neg, -1.0, 0.0)

    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        pad_t, pad_b, pad_l, pad_r = self.value
        N, C, H, W = x.shape
        H_out = H + pad_t + pad_b
        W_out = W + pad_l + pad_r

        out = torch.empty((N, C, H_out, W_out), dtype=x.dtype, device=x.device)
        total = N * C * H_out * W_out

        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _pad_sign_kernel[grid](
            x, out,
            total,
            H, W,
            H_out, W_out,
            pad_t, pad_l,
            BLOCK_SIZE=BLOCK,
        )
        return out
