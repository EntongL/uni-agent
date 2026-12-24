import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_lastdim_kernel(
    x_ptr, out_ptr,
    S0, S1, S2,        # outer shape sizes (b, c, h)
    L,                 # last-dim length (w)
    BLOCK_L: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    h = tl.program_id(2)

    base = ((b * S1 + c) * S2 + h) * L
    offs = tl.arange(0, BLOCK_L)
    mask = offs < L

    acc = tl.zeros((BLOCK_L,), dtype=x_ptr.dtype.element_ty)
    for j in tl.range(0, L, BLOCK_L):
        col = j + offs
        m = col < L
        v = tl.load(x_ptr + base + col, mask=m, other=0.0)
        v = tl.where(tl.isnan(v), 0.0, v)
        acc += v

    s = tl.sum(acc)
    out_base = (b * S1 + c) * S2 + h
    tl.store(out_ptr + out_base, s)


class ModelNew(nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        x = x.contiguous()
        ax = self.axis
        nd = x.dim()

        if ax == nd - 1:
            # canonical contiguous last-dim reduction
            B, C, H, W = x.shape
            out = torch.empty((B, C, H), device=x.device, dtype=x.dtype)
            BLOCK_L = max(16, triton.next_power_of_2(W))
            grid = (B, C, H)
            _nansum_lastdim_kernel[grid](x, out, C, H, W, W, BLOCK_L=BLOCK_L)
            return out

        # General axis: permute target axis to last, reduce, permute back.
        # Permute is a view/data-move only; the operator reduction stays in Triton.
        rev = list(range(nd))
        rev.remove(ax)
        perm_in = rev + [ax]
        shape_p = list(x.shape)
        shape_p = [shape_p[i] for i in perm_in]
        x_p = x.permute(perm_in)
        # ensure physical layout so last-dim stride == 1 for the kernel
        x_p = x_p.contiguous()
        sp = list(x_p.shape)
        L = sp[-1]
        outer = sp[:-1]
        # flatten outer dims for grid simplicity via a reshape-friendly approach:
        # use a single fused grid over flattened outer using 3D launch when 4D.
        # General fallback: flatten outer to (O,) by reshaping x_p to (O, L).
        O = 1
        for s in outer:
            O *= s
        x2 = x_p.reshape(O, L)
        out2 = torch.empty((O,), device=x.device, dtype=x.dtype)
        BLOCK_L = max(16, triton.next_power_of_2(L))
        _nansum_row_kernel[(O,)](x2, out2, L, BLOCK_L=BLOCK_L)
        out_shape = list(x.shape)
        del out_shape[ax]
        res = out2.reshape(out_shape)
        return res


@triton.jit
def _nansum_row_kernel(
    x_ptr, out_ptr,
    L,
    BLOCK_L: tl.constexpr,
):
    o = tl.program_id(0)
    base = o.to(tl.int64) * L
    offs = tl.arange(0, BLOCK_L)
    mask = offs < L
    acc = tl.zeros((BLOCK_L,), dtype=x_ptr.dtype.element_ty)
    for j in tl.range(0, L, BLOCK_L):
        col = j + offs
        m = col < L
        v = tl.load(x_ptr + base + col, mask=m, other=0.0)
        v = tl.where(tl.isnan(v), 0.0, v)
        acc += v
    s = tl.sum(acc)
    tl.store(out_ptr + o, s)
