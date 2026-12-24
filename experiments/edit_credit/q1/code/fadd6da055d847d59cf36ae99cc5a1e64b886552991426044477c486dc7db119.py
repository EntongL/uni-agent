import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator (Model.forward):
#       x = torch.sigmoid(x)
#       x = x + self.param          # param broadcasts over x
#       return x
#
# Flattened elementwise:  out[i] = sigmoid(x[i]) + param[i % pnumel]
#   pnumel == 1  -> scalar broadcast  (param[0] added everywhere)
#   pnumel == n  -> elementwise add
# One canonical 1-D elementwise Triton kernel covers both via the modulo index.
# ---------------------------------------------------------------------------


@triton.jit
def _sigmoid_param_add_kernel(
    x_ptr, p_ptr, out_ptr,
    n,            # numel of x (flattened)
    pnumel,       # numel of param (flattened); broadcast stride via i % pnumel
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    xv = tl.load(x_ptr + offs, mask=mask)
    pi = offs % pnumel                       # broadcast index into param
    pv = tl.load(p_ptr + pi, mask=mask)
    yv = tl.sigmoid(xv) + pv
    tl.store(out_ptr + offs, yv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, parameter_size):
        super().__init__()
        if isinstance(parameter_size, int):
            pshape = (int(parameter_size),)
        else:
            pshape = tuple(int(s) for s in torch.Size(parameter_size))
        self.param = nn.Parameter(torch.randn(pshape))

    def forward(self, x):
        xf = x.reshape(-1)
        if not xf.is_contiguous():
            xf = xf.contiguous()
        pf = self.param.reshape(-1)
        if not pf.is_contiguous():
            pf = pf.contiguous()

        n = int(xf.numel())
        pnumel = int(pf.numel())

        out_flat = torch.empty(x.shape, dtype=xf.dtype, device=xf.device)
        outf = out_flat.reshape(-1)

        BLOCK_SIZE = 128
        nblk = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
        # keep grid small & safe; n here is tiny (==1) so nblk is 1.
        grid = (nblk,)
        _sigmoid_param_add_kernel[grid](xf, pf, outf, n, pnumel, BLOCK_SIZE=BLOCK_SIZE)
        return out_flat
