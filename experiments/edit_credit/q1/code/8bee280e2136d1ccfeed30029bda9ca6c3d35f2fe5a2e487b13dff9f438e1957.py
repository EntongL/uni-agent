import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixelshuffle_sum_kernel(
    x_ptr, out_ptr,
    C, H, W,
    r, s,
    BLOCK_N: tl.constexpr,
):
    # Reference:
    #   y = PixelShuffle(r)(x)   -> y[b, c, h, w] = x[b, c*r*s + (h % r)*s + (w % s), h // r, w // s]
    #   out = sum(y, dim=1, keepdim=True)
    # So out[b, 0, h, w] = sum_{c=0}^{C/(r*s)-1} x[b, c*r*s + (h % r)*s + (w % s), h // r, w // s]
    #
    # We tile the output spatial dimension (Hr*Ws) as a flat 1D vector to avoid
    # 2D broadcast patterns that the NPU backend rejects.
    pid_b = tl.program_id(0)
    pid_n = tl.program_id(1)

    Hr = H * r
    Ws = W * s
    n0 = pid_n * BLOCK_N
    n_off = n0 + tl.arange(0, BLOCK_N)

    # flat output spatial index -> (h, w)
    h = n_off // Ws
    w = n_off % Ws

    hq = h // r
    wq = w // s
    hr = h % r
    wr = w % s

    # per-element channel offset within the r*s block: (h % r)*s + (w % s)
    ch_off = hr * s + wr
    # per-element spatial offset: (h//r)*W + (w//s)
    sp_off = hq * W + wq

    # number of output channels after pixel shuffle = C / (r*s)
    n_out_c = C // (r * s)

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for c in range(n_out_c):
        ch = c * (r * s) + ch_off
        src = x_ptr + pid_b * (C * H * W) + ch * (H * W) + sp_off
        vals = tl.load(src)
        acc += vals

    out_off = pid_b * (Hr * Ws) + n_off
    tl.store(out_ptr + out_off, acc)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = upscale_factor
        self.s = upscale_factor

    def forward(self, x):
        B, C, H, W = x.shape
        r = self.r
        s = self.s
        dev = x.device
        Hr = H * r
        Ws = W * s
        out = torch.empty((B, 1, Hr, Ws), dtype=x.dtype, device=dev)

        BN = 256
        _pixelshuffle_sum_kernel[(B, triton.cdiv(Hr * Ws, BN))](
            x, out, C, H, W, r, s, BLOCK_N=BN,
        )
        return out
