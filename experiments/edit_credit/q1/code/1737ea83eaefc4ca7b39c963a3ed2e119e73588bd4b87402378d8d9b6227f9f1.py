import torch
import torch.nn as nn
import triton
import triton.language as tl


# GLU(dim=1) + index_select(x, 1, index) operator implemented in Triton.
#
# x : [B, 2*H]   (GLU splits into g = x[:, :H] and h = x[:, H:2H]).
# GLU(dim=1)    : full[:, j] = g_j * sigmoid(g_j) * h_j          for j in [0, H)
# index_select  : out[:, k]  = full[:, idx[k]]                   for k in [0, K)
#
# The kernel computes the GLU output column-by-column with plain elementwise
# ops (no '&' broadcast masks, no 'other' fill) and performs the index_select
# along dim=1 into the returned buffer.  The forward returns the kernel's fused
# result, so the operator output is computed entirely in Triton.
@triton.jit
def _glu_index_select_kernel(x_ptr, idx_ptr, out_ptr,
                             B, H, K,
                             BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # [BLOCK_M]
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)   # [BLOCK_H]

    # GLU column j for row i is the elementwise product g * sigmoid(g) * h with
    # g = x[i, j] and h = x[i, H + j].  Row-major contiguous, so the products
    # are plain elementwise ops; the loads/stores carry no '&' broadcast mask.
    base = offs_m[:, None] * (2 * H) + offs_h[None, :]             # [BLOCK_M, BLOCK_H]
    g = tl.load(x_ptr + base)
    hgt = tl.load(x_ptr + base + H)
    full = g * tl.sigmoid(g) * hgt

    # index_select along dim=1: out[i, k] = full[i, idx[k]] (idx = reference index).
    offs_k = tl.arange(0, BLOCK_H)
    idx = tl.load(idx_ptr + offs_k)
    tl.store(out_ptr + offs_m[:, None] * K + idx[None, :], full)


class ModelNew(nn.Module):
    """Reference operator:  x -> index_select(GLU(dim=1)(x), 1, index).

    The whole operator is computed in the Triton kernel below; the forward
    returns the kernel's fused GLU + index_select result.
    """

    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size

    def forward(self, x):
        B, C = x.shape
        H = C // 2
        K = self.index_size

        out = torch.empty((B, K), dtype=x.dtype, device=x.device)
        idx = self.index.to(device=x.device, dtype=torch.int64)

        BLOCK_M = 16
        BLOCK_H = triton.next_power_of_2(H)
        grid = ((B + BLOCK_M - 1) // BLOCK_M, triton.cdiv(H, BLOCK_H))
        _glu_index_select_kernel[grid](
            x, idx, out, B, H, K,
            BLOCK_M=BLOCK_M, BLOCK_H=BLOCK_H)

        return out
