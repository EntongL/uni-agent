import torch
import torch.nn as nn
import triton
import triton.language as tl

__all__ = ["ModelNew"]


@triton.jit
def _isin_any_row_kernel(
    x_ptr,
    elements_ptr,
    out_ptr,
    R,
    S,
    x_row_stride,
    x_col_stride,
    e_stride,
    E,
    BLOCK_R: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    r = tl.arange(0, BLOCK_R)
    s = tl.arange(0, BLOCK_S)
    e = tl.arange(0, BLOCK_E)
    mr = r < R
    ms = s < S
    me = e < E
    xp = x_ptr + r[:, None] * x_row_stride + s[None, :] * x_col_stride
    xt = tl.load(xp, mask=mr[:, None] & ms[None, :], other=float("-inf"))
    ep = elements_ptr + e * e_stride
    et = tl.load(ep, mask=me, other=float("-inf"))
    eq = (xt[:, :, None] == et[None, None, :])
    ra = tl.max(eq, 2)
    tl.store(out_ptr + r, tl.max(ra, 1))


@triton.jit
def _global_any_kernel(ra_ptr, out_ptr, R, BLOCK_R: tl.constexpr):
    r = tl.arange(0, BLOCK_R)
    v = tl.load(ra_ptr + r, mask=r < R, other=False)
    tl.store(out_ptr, tl.max(v, 0))


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        dev = x.device
        R, S = x.shape[0], x.shape[1]
        E = elements.numel()
        if E == 0:
            return torch.tensor(False, device=dev, dtype=torch.bool)
        x_c = x.contiguous()
        e_c = elements.reshape(-1).contiguous()
        ra = torch.empty(R, device=dev, dtype=torch.bool)
        out = torch.empty((), device=dev, dtype=torch.bool)
        _isin_any_row_kernel[(1,)](
            x_c,
            e_c,
            ra,
            R,
            S,
            x_c.stride(0),
            x_c.stride(1),
            1,
            E,
            BLOCK_R=R,
            BLOCK_S=S,
            BLOCK_E=E,
        )
        _global_any_kernel[(1,)](ra, out, R, BLOCK_R=R)
        return out
