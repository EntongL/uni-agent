import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_approx(x):
    # Abramowitz-Stegun approximation, |err| < 1.5e-7
    ax = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = t * (0.254829592
                + t * (-0.284496736
                       + t * (1.421413741
                              + t * (-1.453152027
                                     + t * 1.061405429))))
    result = 1.0 - poly * tl.exp(-ax * ax)
    return tl.where(x >= 0, result, -result)


@triton.jit
def _upsample_bilinear_erf_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    H_out, W_out,
    TOTAL,
    GRID: tl.constexpr,
):
    for pid in tl.range(0, TOTAL, GRID, num_stages=1):
        n = pid // (C * H_out * W_out)
        rem = pid % (C * H_out * W_out)
        c = rem // (H_out * W_out)
        rem2 = rem % (H_out * W_out)
        h_out = rem2 // W_out
        w_out = rem2 % W_out

        y = (h_out + 0.5) * (H.to(tl.float32) / H_out.to(tl.float32)) - 0.5
        y0 = tl.maximum(y, 0.0)
        y0i = tl.minimum(y0.to(tl.int32), H - 1)
        y1i = tl.minimum(y0i + 1, H - 1)
        fy = y0 - y0i.to(tl.float32)

        xx = (w_out + 0.5) * (W.to(tl.float32) / W_out.to(tl.float32)) - 0.5
        x0 = tl.maximum(xx, 0.0)
        x0i = tl.minimum(x0.to(tl.int32), W - 1)
        x1i = tl.minimum(x0i + 1, W - 1)
        fx = x0 - x0i.to(tl.float32)

        base = (n * C + c) * H * W
        v00 = tl.load(x_ptr + base + y0i * W + x0i)
        v01 = tl.load(x_ptr + base + y0i * W + x1i)
        v10 = tl.load(x_ptr + base + y1i * W + x0i)
        v11 = tl.load(x_ptr + base + y1i * W + x1i)

        top = v00 + (v01 - v00) * fx
        bot = v10 + (v11 - v10) * fx
        val = top + (bot - top) * fy

        result = _erf_approx(val)

        tl.store(out_ptr + (n * C + c) * H_out * W_out + h_out * W_out + w_out,
                 result)


@triton.jit
def _upsample_nearest_erf_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    H_out, W_out,
    TOTAL,
    GRID: tl.constexpr,
):
    for pid in tl.range(0, TOTAL, GRID, num_stages=1):
        n = pid // (C * H_out * W_out)
        rem = pid % (C * H_out * W_out)
        c = rem // (H_out * W_out)
        rem2 = rem % (H_out * W_out)
        h_out = rem2 // W_out
        w_out = rem2 % W_out

        y0i = tl.minimum((h_out * H) // H_out, H - 1)
        x0i = tl.minimum((w_out * W) // W_out, W - 1)

        base = (n * C + c) * H * W
        val = tl.load(x_ptr + base + y0i * W + x0i)

        result = _erf_approx(val)

        tl.store(out_ptr + (n * C + c) * H_out * W_out + h_out * W_out + w_out,
                 result)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        sf = self.scale_factor
        if isinstance(sf, (tuple, list)):
            H_out, W_out = int(H * sf[0]), int(W * sf[1])
        else:
            H_out, W_out = int(H * sf), int(W * sf)
        out = torch.empty((N, C, H_out, W_out), dtype=x.dtype, device=x.device)
        total = N * C * H_out * W_out
        grid = (256,)
        if self.mode == "nearest":
            _upsample_nearest_erf_kernel[grid](
                x, out, N, C, H, W, H_out, W_out, total, GRID=256,
            )
        else:
            _upsample_bilinear_erf_kernel[grid](
                x, out, N, C, H, W, H_out, W_out, total, GRID=256,
            )
        return out
