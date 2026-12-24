import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_unfold_kernel(
    x_ptr,
    out_ptr,
    N,
    C,
    H,
    W,
    h,
    w,
    Hout,
    Wout,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    L = Hout * Wout
    cols_per_n = C * L
    n = pid // cols_per_n
    c_l = pid % cols_per_n
    c = c_l // L
    l = c_l % L
    i = l // Wout
    j = l % Wout
    ci = i * h
    cj = j * w
    for base in tl.range(0, h * w, BLOCK):
        off = base + tl.arange(0, BLOCK)
        mask = off < h * w
        di = off // w
        dj = off % w
        idx = ((n * C + c) * H + (ci + di)) * W + (cj + dj)
        v = tl.load(x_ptr + idx, mask=mask)
        v = tl.cos(v)
        tl.store(out_ptr + pid * (h * w) + off, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.feature_dim = feature_dim

    def forward(self, x):
        if isinstance(self.feature_dim, (tuple, list)):
            h, w = int(self.feature_dim[0]), int(self.feature_dim[1])
        else:
            h = w = int(self.feature_dim)
        N, C, H, W = x.shape
        Hout = H - h + 1
        Wout = W - w + 1
        L = Hout * Wout
        out = torch.empty((N, C * L, h * w), dtype=x.dtype, device=x.device)
        total = N * C * L
        if total > 0:
            BLOCK = 64
            grid = (total,)
            _cos_unfold_kernel[grid](
                x,
                out,
                N,
                C,
                H,
                W,
                h,
                w,
                Hout,
                Wout,
                BLOCK=BLOCK,
            )
        return out
