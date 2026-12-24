import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Reference operator (parameter-free in this build):
#   g   = F.glu(x, dim=1)          # split last-dim-in-1 in half: x1=x[:, :DH], x2=x[:, DH:]
#                                   # g = x1 * sigmoid(x2)          shape (N, DH)
#   v   = g[0]                      # shape (DH,)
#   out = torch.diag(v)             # (DH, DH) diagonal matrix, out[i,i]=v[i], else 0
# Here N==1, x shape (1, H), DH = H//2.  out[i,i] = x[0,i] * sigmoid(x[0, i+DH]).


@triton.jit
def _glu_diag_elem_kernel(Xptr, TMPptr, DH, H,
                          BLOCK_D: tl.constexpr):
    """TMP[i] = x[0,i] * sigmoid(x[0, i+DH]) for i in [0, DH)."""
    i = tl.arange(0, BLOCK_D)
    m = i < DH
    x1 = tl.load(Xptr + i, mask=m, other=0.0)              # x[0, i]
    x2 = tl.load(Xptr + DH + i, mask=m, other=0.0)         # x[0, DH+i]
    g = x1 * tl.sigmoid(x2)
    tl.store(TMPptr + i, g, mask=m)


@triton.jit
def _scatter_diag_kernel(TMPptr, OPtr, DH,
                         BLOCK_D: tl.constexpr):
    """out[i,j] = TMP[i] if i==j else 0 ; out is (DH, DH). One program per row i."""
    i = tl.program_id(0)
    j = tl.arange(0, BLOCK_D)
    jm = j < DH
    diagv = tl.load(TMPptr + i)
    val = tl.where(j == i, diagv, 0.0)
    tl.store(OPtr + i * DH + j, val, mask=jm)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.input_size = input_size
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        N, H = x.shape
        DH = H // 2
        dev = x.device

        tmp = torch.empty((DH,), dtype=x.dtype, device=dev)
        out = torch.empty((DH, DH), dtype=x.dtype, device=dev)

        BLOCK_D1 = triton.next_power_of_2(DH)
        _glu_diag_elem_kernel[(1,)](
            x, tmp, DH, H,
            BLOCK_D=BLOCK_D1,
        )
        BLOCK_D2 = triton.next_power_of_2(DH)
        _scatter_diag_kernel[(DH,)](
            tmp, out, DH,
            BLOCK_D=BLOCK_D2,
        )
        return out
