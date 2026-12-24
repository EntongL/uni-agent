import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_max_kernel(X, W, OUT,
                      H, Wd,
                      CHW,   # C*H*Wd  (per-batch stride)
                      HW,    # H*Wd
                      BLOCK_H: tl.constexpr,
                      BLOCK_W: tl.constexpr,
                      C: tl.constexpr):
    """One program per (batch, spatial tile). Iterates over all channels,
    applies per-channel PReLU, keeps running spatial max."""
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    base_h = pid_h * BLOCK_H
    base_w = pid_w * BLOCK_W

    h_idx = base_h + tl.arange(0, BLOCK_H)
    w_idx = base_w + tl.arange(0, BLOCK_W)

    h_mask = h_idx < H
    w_mask = w_idx < Wd
    mask2d = h_mask[:, None] & w_mask[None, :]

    NEG_INF = float("-inf")
    mmax = tl.full((BLOCK_H, BLOCK_W), NEG_INF, dtype=X.dtype.element_ty)

    batch_off = pid_b * CHW

    for c in tl.static_range(C):
        sp = h_idx[:, None] * Wd + w_idx[None, :]
        x_ptr = X + batch_off + c * HW + sp
        x = tl.load(x_ptr, mask=mask2d, other=float("-inf"))
        w_c = tl.load(W + c)
        pos = tl.maximum(x, 0.0)
        neg = tl.minimum(x, 0.0)
        y = pos + w_c * neg
        mmax = tl.maximum(mmax, y)

    out_off = pid_b * HW + h_idx[:, None] * Wd + w_idx[None, :]
    out_ptr = OUT + out_off
    tl.store(out_ptr, mmax, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super(ModelNew, self).__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        # x: (N, C, H, W)
        N, C, H, Wd = x.shape
        HW = H * Wd
        CHW = C * HW
        x = x.contiguous()
        w = self.prelu.weight

        out = torch.empty((N, H, Wd), dtype=x.dtype, device=x.device)

        BLOCK_H = 16
        BLOCK_W = 16

        grid = (N, triton.cdiv(H, BLOCK_H), triton.cdiv(Wd, BLOCK_W))

        _prelu_max_kernel[grid](x, w, out, H, Wd, CHW, HW,
                                BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, C=C)

        return out
