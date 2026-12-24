import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bilinear_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    H_out, W_out,
    BLOCK: tl.constexpr,
):
    # each program handles one (b, c, h_out) row of W_out outputs
    pid = tl.program_id(0)
    h_out = pid // (B * C)
    bc = pid % (B * C)
    c = bc // B
    b = bc % B

    # source y coordinate (align_corners=True)
    src_y = h_out.to(tl.float32) * ((H - 1) / (H_out - 1))
    y0 = tl.minimum(src_y.to(tl.int32), H - 1)
    y1 = tl.minimum(y0 + 1, H - 1)
    wy = src_y - y0.to(tl.float32)
    wy0 = 1.0 - wy

    w = tl.arange(0, BLOCK)
    mask_w = w < W_out

    # source x coordinates (align_corners=True)
    src_x = w.to(tl.float32) * ((W - 1) / (W_out - 1))
    x0 = tl.minimum(src_x.to(tl.int32), W - 1)
    x1 = tl.minimum(x0 + 1, W - 1)
    wx = src_x - x0.to(tl.float32)
    wx0 = 1.0 - wx

    base = (b * C + c) * H * W

    v00 = tl.load(x_ptr + base + y0 * W + x0, mask=mask_w, other=0.0).to(tl.float32)
    v01 = tl.load(x_ptr + base + y0 * W + x1, mask=mask_w, other=0.0).to(tl.float32)
    v10 = tl.load(x_ptr + base + y1 * W + x0, mask=mask_w, other=0.0).to(tl.float32)
    v11 = tl.load(x_ptr + base + y1 * W + x1, mask=mask_w, other=0.0).to(tl.float32)

    top = v00 * wx0 + v01 * wx
    bot = v10 * wx0 + v11 * wx
    val = top * wy0 + bot * wy

    tl.store(out_ptr + (b * C + c) * H_out * W_out + h_out * W_out + w, val.to(out_ptr.dtype.element_ty), mask=mask_w)


@triton.jit
def _logsoftmax_kernel(
    x_ptr, out_ptr,
    N, C, HW,
    BLOCK: tl.constexpr,
):
    # each program loops over (n, h) columns across C channels
    total = N * HW
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for col in range(pid, total, nprog):
        hw = col % HW
        n = col // HW

        base = n * C * HW + hw
        c = tl.arange(0, BLOCK)
        mask = c < C
        x = tl.load(x_ptr + base + c * HW, mask=mask, other=float('-inf')).to(tl.float32)
        xmax = tl.max(x, axis=0)
        exp = tl.exp(x - xmax)
        lse = tl.log(tl.sum(exp, axis=0))
        out = x - xmax - lse
        tl.store(out_ptr + base + c * HW, out.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, interpolation_scale_factor, mode, logsoftmax_dim):
        super().__init__()
        self.interpolation_scale_factor = interpolation_scale_factor
        self.mode = mode
        self.logsoftmax_dim = logsoftmax_dim

    def forward(self, x):
        scale = self.interpolation_scale_factor
        B, C, H, W = x.shape
        H_out = int(H * scale)
        W_out = int(W * scale)

        x = x.contiguous()
        interp = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype)

        if self.mode == "bilinear":
            block_w = triton.next_power_of_2(W_out)
            _bilinear_kernel[(B * C * H_out,)](
                x, interp, B, C, H, W, H_out, W_out,
                BLOCK=block_w,
            )
        else:
            interp.copy_(F.interpolate(x, scale_factor=scale, mode=self.mode))

        out = torch.empty_like(interp)
        HW = H_out * W_out
        N = B
        block_c = triton.next_power_of_2(C)
        _logsoftmax_kernel[(256,)](
            interp, out, N, C, HW, BLOCK=block_c,
        )
        return out
