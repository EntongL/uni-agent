import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_avgpool2d_kernel(X, Out,
                           N, C, H, W, Hout, Wout,
                           BLOCK_W: tl.constexpr):
    pid_row = tl.program_id(0)   # indexes N*C*Hout flattened
    pid_w = tl.program_id(1)     # tile index over Wout

    # decode pid_row -> (n, c, oh)
    oh = pid_row % Hout
    tmp = pid_row // Hout
    c = tmp % C
    n = tmp // C

    w_idx = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    mask_w = w_idx < Wout

    # input row base for (n, c, 2*oh): x[n, c, 2*oh, :]
    base = ((n * C + c) * H + 2 * oh) * W

    off00 = base + 2 * w_idx
    off01 = off00 + 1
    off10 = off00 + W
    off11 = off10 + 1

    v00 = tl.load(X + off00, mask=mask_w, other=0.0)
    v01 = tl.load(X + off01, mask=mask_w, other=0.0)
    v10 = tl.load(X + off10, mask=mask_w, other=0.0)
    v11 = tl.load(X + off11, mask=mask_w, other=0.0)

    s = tl.maximum(v00, 0.0) + tl.maximum(v01, 0.0) \
        + tl.maximum(v10, 0.0) + tl.maximum(v11, 0.0)
    res = s / 4.0

    out_base = ((n * C + c) * Hout + oh) * Wout
    tl.store(Out + out_base + w_idx, res, mask=mask_w)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        Hout = H // 2
        Wout = W // 2

        out = torch.empty((N, C, Hout, Wout), device=x.device, dtype=x.dtype)

        BLOCK_W = 16
        grid = (N * C * Hout, triton.cdiv(Wout, BLOCK_W))
        _relu_avgpool2d_kernel[grid](
            x, out,
            N, C, H, W, Hout, Wout,
            BLOCK_W=BLOCK_W,
        )
        return out
