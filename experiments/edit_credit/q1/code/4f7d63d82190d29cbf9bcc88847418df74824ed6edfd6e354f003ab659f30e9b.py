import torch
import triton
import triton.language as tl


@triton.jit
def _pixel_shuffle_mean_kernel(
    X_ptr, OUT_ptr,
    B, C, H, W, r,
    HW,
    C_r2,
    BLOCK_C: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)

    h = pid_oh // r
    i = pid_oh % r
    w = pid_ow // r
    j = pid_ow % r

    r2 = r * r
    base_ch = i * r + j

    c_offs = tl.arange(0, BLOCK_C)
    c_mask = c_offs < C
    ch_indices = base_ch + c_offs * r2

    # X shape (B, C_r2, H, W) contiguous
    # X[b, ch, h, w] offset = ((b * C_r2 + ch) * H + h) * W + w
    x_ptrs = X_ptr + ((pid_b * C_r2 + ch_indices) * H + h) * W + w
    x_vals = tl.load(x_ptrs, mask=c_mask, other=0.0)
    result = tl.sum(x_vals) / C

    # OUT shape (B, 1, H*r, W*r) contiguous
    # OUT[b, 0, oh, ow] offset = (b * (H*r) + oh) * (W*r) + ow
    out_h_r = H * r
    out_w_r = W * r
    out_offset = (pid_b * out_h_r + pid_oh) * out_w_r + pid_ow
    tl.store(OUT_ptr + out_offset, result)


class ModelNew(torch.nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = upscale_factor

    def forward(self, x):
        B, C_r2, H, W = x.shape
        r = self.r
        C = C_r2 // (r * r)
        out_h = H * r
        out_w = W * r
        out = torch.empty((B, 1, out_h, out_w), dtype=x.dtype, device=x.device)

        BLOCK_C = triton.next_power_of_2(C)
        grid = (B, out_h, out_w)
        _pixel_shuffle_mean_kernel[grid](
            x, out,
            B, C, H, W, r,
            H * W,
            C_r2,
            BLOCK_C=BLOCK_C,
        )
        return out
