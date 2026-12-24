import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll3d_kernel(
    x_ptr, y_ptr,
    M, N, P,
    s0, s1,
    BLOCK_P: tl.constexpr,   # == P, number of k elements per (i,j) element
):
    """out[i,j,k] = x[(i-s0)%M, (j-s1)%N, k]  (roll along dims 0,1)

    Each program handles one (i,j) element (pid0 == its linear index) and
    copies its full contiguous k-block of P values to the rolled location.
    """
    pid = tl.program_id(0)

    i = pid // N
    j = pid % N
    si = (i - s0) % M
    sj = (j - s1) % N

    base_s = (si * N + sj) * P
    base_d = (i * N + j) * P

    k = tl.arange(0, BLOCK_P)
    offs_s = base_s + k
    offs_d = base_d + k

    vals = tl.load(x_ptr + offs_s)
    tl.store(y_ptr + offs_d, vals)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        M, N, P = x.shape
        s0 = self.shift[0]
        s1 = self.shift[1]
        y = torch.empty_like(x)
        grid = (M * N,)
        _roll3d_kernel[grid](
            x, y,
            M, N, P,
            s0, s1,
            BLOCK_P=P,
        )
        return y
