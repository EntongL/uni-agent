import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_rsqrt_kernel(
    X, OUT,
    C, H, W,
    PH, PW,
    NPW,   # W // PW  (patches across width)
    NPH,   # H // PH  (patches down height)
):
    pid = tl.program_id(0)  # over N * C
    n = pid // C
    c = pid % C

    i_idx = tl.arange(0, PH)          # (PH,)
    w_idx = tl.arange(0, W)           # (W,)  where W == NPW * PW

    # spatial base pointer for x[n, c, :, :]
    base = X + (n * C + c) * (H * W)

    # acc[i, j] accumulates sum_{a,b} x[n,c,a*PH+i, b*PW+j]^2
    # We loop over a (NPH row-blocks). For each a, load the PH-row strip of width W,
    # regroup the W column axis into (PW, NPW) == (j, b), square, sum over b (NPW).
    # contrib[i, j] = sum_b strip[i, b*PW+j]^2 ; acc += contrib.

    j_idx = tl.arange(0, PW)          # (PW,)
    npw_idx = tl.arange(0, NPW)       # (NPW,)

    acc = tl.zeros((PH, PW), dtype=X.dtype.element_ty)

    a0 = tl.program_id(0)  # placeholder to keep register; real loop below
    for a in range(0, NPH):
        row_base = a * PH
        # strip[i, col] = x[n,c,row_base+i, col]; shape (PH, W)
        rows = (row_base + i_idx)[:, None]      # (PH,1)
        cols = w_idx[None, :]                   # (1,W)
        strip = tl.load(base + rows * W + cols)  # (PH, W)
        ss = strip * strip                       # (PH, W)
        # regroup W axis (col = b*PW + j) -> we need sum over b of ss[i, b*PW+j]
        # Build gather index: for output (i, j), sum over b.
        # Reshape ss (PH, W) -> (PH, NPW, PW) is NOT direct because col=b*PW+j means
        # col index linear = b*PW+j, i.e. major b. So W axis order is [b0j0,b0j1..b0jPW-1,b1j0..]
        # i.e. (NPW, PW) with b major. reshape (PH, NPW, PW) then sum axis=1.
        ss3 = tl.reshape(ss, (PH, NPW, PW))
        contrib = tl.sum(ss3, 1)   # (PH, PW)
        acc += contrib

    res = tl.rsqrt(acc + 1e-8)     # (PH, PW)

    CPHPW = C * PH * PW
    out_base = OUT + n * CPHPW
    # m = c*PH*PW + i*PW + j ; out[n, m, 0] flat = n*CPHPW + m
    m_offs = c * (PH * PW) + i_idx[:, None] * PW + j_idx[None, :]
    tl.store(out_base + m_offs, res)


class ModelNew(nn.Module):
    def __init__(self, patch_size):
        super().__init__()
        self.patch_size = patch_size

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        PH, PW = self.patch_size
        NPH = H // PH
        NPW = W // PW
        CPHPW = C * PH * PW
        out = torch.empty((N, CPHPW, 1), device=x.device, dtype=x.dtype)
        _unfold_rsqrt_kernel[(N * C,)](
            x, out,
            C, H, W,
            PH, PW,
            NPW, NPH,
        )
        return out


def get_inputs():
    batch_size = 16
    in_channels = 3
    height = 256
    width = 256
    patch_size = (8, 8)
    x = torch.randn(batch_size, in_channels, height, width)
    return [x]


def get_init_inputs():
    return [(8, 8)]
