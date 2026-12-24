import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(X_ptr, IDX_ptr, Out_ptr,
                             batch_size, half, index_size,
                             BLOCK_SIZE: tl.constexpr):
    # Fused nn.GLU(dim=1) + torch.index_select(dim=1, self.index).
    #
    # Reference:
    #   y   = nn.GLU(dim=1)(x)                        -> [batch, half]
    #   out = torch.index_select(y, 1, self.index)     -> [batch, index_size]
    #
    # For a [batch, 2*half] row-major input, GLU(dim=1) computes
    #   y[r, j] = x[r, j] * sigmoid(x[r, j + half])
    # and index_select gathers, for each position i, column j = IDX[i]:
    #   out[r, i] = y[r, IDX[i]] = x[r, IDX[i]] * sigmoid(x[r, IDX[i] + half])
    #
    # The gather is done with the real index tensor (valid for any permutation),
    # and the two GLU partners are computed in-register.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < batch_size * index_size

    r = offs // index_size            # row in [0, batch_size)
    i = offs % index_size             # output position in [0, index_size)

    idx = tl.load(IDX_ptr + i, mask=mask, other=0).to(tl.int32)  # column j
    base = r * half
    first = tl.load(X_ptr + base + idx, mask=mask, other=0.0)
    second = tl.load(X_ptr + base + (half + idx), mask=mask, other=0.0)

    out = first * tl.sigmoid(second)
    tl.store(Out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self.index_size = index_size
        self.half = input_size // 2

    def forward(self, x):
        batch_size = x.shape[0]
        index_size = self.index_size
        half = self.half
        idx = self.index
        out = torch.empty((batch_size, index_size), device=x.device, dtype=x.dtype)

        total = batch_size * index_size
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _glu_index_select_kernel[grid](x, idx, out, batch_size, half, index_size,
                                       BLOCK_SIZE=BLOCK_SIZE)
        return out
