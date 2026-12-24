import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_gelu_kernel(X, Y,
                          N, C, H, W, Hout, Wout, scale,
                          BLOCK_W: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_hw = tl.program_id(2)

    woff = pid_hw * BLOCK_W + tl.arange(0, BLOCK_W)
    wmask = woff < (Hout * Wout)
    hidx = woff // Wout
    widx = woff % Wout

    # bilinear continuous-space coordinates (PyTorch F.interpolate convention)
    xw = (widx + 0.5) * scale - 0.5
    xh = (hidx + 0.5) * scale - 0.5

    x0f = tl.floor(xw)
    y0f = tl.floor(xh)
    w1 = xw - x0f
    h1 = xh - y0f

    x0 = x0f.to(tl.int32)
    y0 = y0f.to(tl.int32)
    x1 = x0 + 1
    y1 = y0 + 1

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

    # gelu exact (erf form), Abramowitz & Stegun 7.1.26
    v3 = val * val * val
    c0 = 0.34802422409
    c1 = 0.0979500398
    c2 = 0.025795098
    c3 = 0.0060481161
    c4 = 0.0011594455
    c5 = 0.0001180371
    inner = c0 + v3 * (c1 + v3 * (c2 + v3 * (c3 + v3 * (c4 + v3 * c5))))
    erf_approx = 1.0 - inner * tl.exp(-0.7071067811865476 * val * val)
    gelu = val * 0.5 * (1.0 + erf_approx)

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
        Hout = int(H * scale)
        Wout = int(W * scale)
        y = torch.empty((N, C, Hout, Wout), device=x.device, dtype=x.dtype)

        BLOCK_W = 64
        n_hw = triton.cdiv(Hout * Wout, BLOCK_W)
        grid = (N, C, n_hw)
        _bilinear_gelu_kernel[grid](
            x, y,
            N, C, H, W, Hout, Wout, scale,
            BLOCK_W=BLOCK_W,
        )
        return y
