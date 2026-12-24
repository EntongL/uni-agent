import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_add_elem(X, P, OUT, total,
                      sx0, sx1, sx2,          # x flat-view shape/stride context (unused for 1D)
                      px_kind,               # 0 => param same numel as x (direct flat); 1 => param is 1-element scalar broadcast
                      BLOCK_SIZE: tl.constexpr):
    # Elementwise: OUT[i] = sigmoid(X[i]) + P[...]
    # X is read flat at offset i. P is read flat at offset i when px_kind==0,
    # otherwise P[0] is broadcast to every i (scalar param).
    gstride = tl.num_programs(0) * BLOCK_SIZE
    for base in tl.range(tl.program_id(0) * BLOCK_SIZE, total, gstride):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        xv = tl.load(X + offs, mask=mask)
        if px_kind == 0:
            pv = tl.load(P + offs, mask=mask)
        else:
            p0 = tl.load(P)
            pv = tl.full((BLOCK_SIZE,), p0, dtype=xv.dtype)
        # sigmoid via numerically-safe exp2 form: 1/(1+exp(-x))
        sxv = tl.sigmoid(xv)
        tl.store(OUT + offs, sxv + pv, mask=mask)


_GRID_PROGS = 256   # fixed launch count (loop tiles cover larger tensors)
_TILE = 1024


class ModelNew(nn.Module):
    def __init__(self, parameter_size):
        super().__init__()
        if isinstance(parameter_size, (torch.Size, list, tuple)):
            shape = [int(s) for s in parameter_size]
        else:
            shape = [int(parameter_size)]
        self._param_shape = tuple(shape)
        self.param = nn.Parameter(torch.randn(*shape))

    def forward(self, x):
        # Operator (reference):  out = torch.sigmoid(x) + self.param
        # x and self.param broadcast elementwise. We keep the whole nonlinear
        # compute in Triton and pass the ORIGINAL tensors straight to the kernel.
        x_in = x
        p_in = self.param

        x_numel = x_in.numel()
        p_numel = p_in.numel()

        # Output has the broadcast shape of (x, param). For the reference contract
        # both are the same element count (here shape [1]); handle the general
        # same-numel elementwise path directly, and a scalar-param broadcast path.
        if p_numel == 1 and x_numel != 1:
            px_kind = 1
            total = x_numel
            # output shape = x shape (scalar param broadcasts)
            out_shape = tuple(x_in.shape)
        else:
            # same numel elementwise (covers the reference [1]+[1] case and any
            # identically-shaped broadcast where numels match)
            px_kind = 0
            total = x_numel
            out_shape = torch.broadcast_shapes(tuple(x_in.shape), tuple(p_in.shape))

        # Make flat, device-contiguous sources for safe 1D pointer loads. x is used
        # as-is when already contiguous; otherwise a flat copy (data movement only).
        xf = x_in.reshape(-1)
        if not xf.is_contiguous():
            xf = xf.contiguous()
        pf = p_in.reshape(-1)
        if not pf.is_contiguous():
            pf = pf.contiguous()

        out = torch.empty(total, device=x_in.device, dtype=x_in.dtype)

        _sigmoid_add_elem[(_GRID_PROGS,)](
            xf, pf, out, total,
            0, 0, 0,
            px_kind,
            BLOCK_SIZE=_TILE,
        )
        return out.reshape(out_shape)
