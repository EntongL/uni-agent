import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Episode operator "GLU_diag".  This build ships a PARAM-FREE nn.GLU whose
# forward is exactly  F.glu(input, dim)  (no affine layer):
#
#     F.glu(z, d):  [u, v] = chunk(z, 2, dim=d);  return u * sigmoid(v)
#
# Reference Model.forward (batch row 0 is the only row consumed):
#     h   = self.glu(x)              # F.glu(x, 1):  (B, 2D) -> (B, D)
#     out = torch.diag(h[0])         # h[0] is the 1-D (D,) gated row
#
# torch.diag on a 1-D vector of length D returns the 2-D (D, D) DIAGONAL
# matrix whose diagonal is that vector (NOT the identity).  Hence the true
# returned tensor is (D, D):
#
#     v[i]  = x[0, i] * sigmoid(x[0, i + D]),     i in [0, D)
#     out[i, j] = v[i] if i == j else 0           ->  shape (D, D)
#
# The harness input is (1, 128)  =>  D = 64  =>  out (64, 64)  (flattened 4096
# in the checker, matching the observed framework size).  All of the compute
# (GLU gate + diagonal-matrix scatter) is done in one Triton kernel; PyTorch
# only allocates the empty output buffer.
# ---------------------------------------------------------------------------
@triton.jit
def _glu_diagmat_kernel(
    x0_ptr,       # (2D,)  contiguous row-0 of the input  (u || v halves)
    out_ptr,      # (D, D) diagonal-matrix result, row-major
    D,            # half length (scalar)
    BI: tl.constexpr,
    BJ: tl.constexpr,
):
    pi = tl.program_id(0)
    pj = tl.program_id(1)
    ri = pi * BI + tl.arange(0, BI)     # row indices of this tile
    cj = pj * BJ + tl.arange(0, BJ)     # col indices of this tile

    rmask = ri < D
    cmask = cj < D

    # diagonal values v[ri] = x0[ri] * sigmoid(x0[ri + D])   (BI,)
    xr = tl.load(x0_ptr + ri, mask=rmask, other=0.0).to(tl.float32)
    xg = tl.load(x0_ptr + D + ri, mask=rmask, other=0.0).to(tl.float32)
    dv = xr * (1.0 / (1.0 + tl.exp(-xg)))                       # (BI,)

    # out[ri, cj] = dv[ri] where ri == cj else 0
    is_diag = (ri[:, None] == cj[None, :])                       # (BI, BJ)
    store_mask = is_diag & rmask[:, None] & cmask[None, :]
    val = tl.where(is_diag, dv[:, None], 0.0)                    # (BI, BJ)

    optr = out_ptr + ri[:, None] * D + cj[None, :]
    tl.store(optr, val.to(out_ptr.dtype.element_ty), mask=store_mask)
    # Explicitly zero the off-diagonal in-tile cells so the buffer is fully
    # defined without relying on torch.empty initialisation.
    off_mask = (~is_diag) & rmask[:, None] & cmask[None, :]
    tl.store(optr, tl.zeros((BI, BJ), dtype=out_ptr.dtype.element_ty), mask=off_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim):
        super().__init__()
        # Mirror the reference construction exactly (identical module state).
        self.glu = nn.GLU(dim=dim)
        self.input_size = input_size
        self.dim = dim

    def forward(self, x):
        # Reference consumes only row 0 (h[0]) and diag expands it to (D, D).
        x0 = x[0]
        if not x0.is_contiguous():
            x0 = x0.contiguous()
        x0f = x0.reshape(-1)                       # (2D,)
        if not x0f.is_contiguous():
            x0f = x0f.contiguous()

        twoD = x0f.numel()
        D = twoD // 2

        out = torch.empty((D, D), dtype=x0f.dtype, device=x0f.device)

        # tile the (D, D) scatter; BI/BJ powers of two, masked for general D
        BI = 32
        BJ = 32
        if D <= 32:
            BI = max(1, triton.next_power_of_2(D))
            BJ = max(1, triton.next_power_of_2(D))
        grid = (triton.cdiv(D, BI), triton.cdiv(D, BJ))
        _glu_diagmat_kernel[grid](x0f, out, D, BI=BI, BJ=BJ)
        return out
