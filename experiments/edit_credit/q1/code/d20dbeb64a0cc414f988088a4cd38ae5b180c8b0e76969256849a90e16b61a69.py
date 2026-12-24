import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (parameter-free in this build):
#   g   = F.glu(x, dim=1)          # x1=x[:, :DH], x2=x[:, DH:]; g = x1 * sigmoid(x2)  (N, DH)
#   v   = g[0]                      # (DH,)
#   out = torch.diag(v)             # (DH, DH): out[i,i]=v[i], off-diag 0
# N==1, x (1, H), DH = H//2.  out[i,i] = x[0,i] * sigmoid(x[0, i+DH]).
#
# Single fused kernel: one program per output row i computes its diagonal scalar
# inline (elementwise GLU-activation, no weights) and scatters the full row.


@triton.jit
def _glu_diag_fused_kernel(Xptr, OPtr, DH,
                           BLOCK_D: tl.constexpr):
    i = tl.program_id(0)
    # diagonal value for row i, computed directly from x (real load / math)
    x1 = tl.load(Xptr + i)                 # x[0, i]
    x2 = tl.load(Xptr + DH + i)            # x[0, DH + i]
    diagv = x1 * tl.sigmoid(x2)

    j = tl.arange(0, BLOCK_D)
    jm = j < DH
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

        out = torch.empty((DH, DH), dtype=x.dtype, device=dev)

        BLOCK_D = triton.next_power_of_2(DH)
        _glu_diag_fused_kernel[(DH,)](
            x, out, DH,
            BLOCK_D=BLOCK_D,
        )
        return out
