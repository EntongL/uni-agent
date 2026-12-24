import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_gelu_kernel(X, Y,
                          C, H, W, Hout, Wout, inv_scale,
                          BLOCK_W: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_hw = tl.program_id(2)

    woff = pid_hw * BLOCK_W + tl.arange(0, BLOCK_W)
    wmask = woff < (Hout * Wout)
    hidx = woff // Wout
    widx = woff % Wout

    # align_corners=False bilinear:
    #   input_coord = (out_idx + 0.5) / scale - 0.5, clamped to [0, dim-1]
    xw = (widx + 0.5) * inv_scale - 0.5
    xh = (hidx + 0.5) * inv_scale - 0.5
    xw = tl.minimum(tl.maximum(xw, 0.0), W - 1.0)
    xh = tl.minimum(tl.maximum(xh, 0.0), H - 1.0)

    x0f = tl.floor(xw)
    y0f = tl.floor(xh)
    w1 = xw - x0f
    h1 = xh - y0f

    x0 = x0f.to(tl.int32)
    y0 = y0f.to(tl.int32)
    x1 = x0 + 1
    y1 = y0 + 1

    # clamp source indices (xw already in [0, W-1]; clamp defensively)
    x0c = tl.minimum(x0, W - 1)
    x1c = tl.minimum(x1, W - 1)
    y0c = tl.minimum(y0, H - 1)
    y1c = tl.minimum(y1, H - 1)

    in_base = (pid_n * C + pid_c) * H * W
    p00 = X + in_base + y0c * W + x0c
    p01 = X + in_base + y0c * W + x1c
    p10 = X + in_base + y1c * W + x0c
    p11 = X + in_base + y1c * W + x1c

    tl00 = tl.load(p00, mask=wmask, other=0.0)
    tl01 = tl.load(p01, mask=wmask, other=0.0)
    tl10 = tl.load(p10, mask=wmask, other=0.0)
    tl11 = tl.load(p11, mask=wmask, other=0.0)

    top = tl00 * (1.0 - w1) + tl01 * w1
    bot = tl10 * (1.0 - w1) + tl11 * w1
    val = top * (1.0 - h1) + bot * h1

    gelu = val * 0.5 * (1.0 + tl.erf(val * 0.7071067811865476))

    out_base = (pid_n * C + pid_c) * Hout * Wout
    out_ptr = Y + out_base + woff
    tl.store(out_ptr, gelu, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = float(scale_factor)
        self.mode = mode

    def forward(self, x):
        N, C, H, W = x.shape
        scale = self.scale_factor
        inv_scale = 1.0 / scale
        Hout = int(H * scale)
        Wout = int(W * scale)
        y = torch.empty((N, C, Hout, Wout), device=x.device, dtype=x.dtype)

        BLOCK_W = 64
        n_hw = triton.cdiv(Hout * Wout, BLOCK_W)
        grid = (N, C, n_hw)
        _bilinear_gelu_kernel[grid](
            x, y,
            C, H, W, Hout, Wout, inv_scale,
            BLOCK_W=BLOCK_W,
        )
        return y
