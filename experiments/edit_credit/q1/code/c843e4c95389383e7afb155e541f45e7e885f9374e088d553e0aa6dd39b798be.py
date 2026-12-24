import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll3d_kernel(
    x_ptr, y_ptr,
    M, N, P,
    s0, s1,
    BLOCK_P: tl.constexpr,
):
    """out[i,j,k] = x[(i-s0)%M, (j-s1)%N, k]  (roll along dims 0,1)

    Flattened over (i,j) into rows r in [0, M*N). Each program copies a
    2D tile of [BLOCK_P, BLOCK_P] over (r, k).
    """
    pid0 = tl.program_id(0)   # over r (M*N rows)
    pid1 = tl.program_id(1)   # over k (P)

    r0 = pid0 * BLOCK_P
    k0 = pid1 * BLOCK_P

    r = r0 + tl.arange(0, BLOCK_P)
    k = k0 + tl.arange(0, BLOCK_P)

    i = r // N
    j = r % N
    si = (i - s0) % M
    sj = (j - s1) % N

    # source (si,sj,k) and dest (i,j,k) as contiguous offsets
    sbase = (si * N + sj) * P + k[None, :]
    dbase = (i * N + j) * P + k[None, :]
    # 2D: r varies along axis 0, k along axis 1
    s_off = sbase[:, :]
    d_off = dbase[:, :]

    vals = tl.load(x_ptr + s_off)
    tl.store(y_ptr + d_off, vals)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        M, N, P = x.shape
        s0 = self.shift[0]
        s1 = self.shift[1]
        y = torch.empty_like(x)
        BP = 32
        rows = M * N
        grid = (rows // BP, P // BP)
        _roll3d_kernel[grid](
            x, y,
            M, N, P,
            s0, s1,
            BLOCK_P=BP,
        )
        return y
