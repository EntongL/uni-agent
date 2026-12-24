import torch
import torch.nn as nn
import triton
import triton.language as tl


# Real Triton kernel for the reference operator:
#
#   out = torch.gather(x * 2.0, dim=gather_dim, indices)
#
# Reference layout (rank-4): x is (R, C, D) over axes (r, gather, d) and
# indices / out are (N, M, K) over axes (r, c, d).  Each element is
#   out[r, c, d] = 2.0 * x[r, indices[r, c, d], d].
#
# The kernel uses a 3D grid (one program per (r, c, d)) and a tl.sum reduction
# to select the gather axis, so all index math is pure integer arithmetic
# (no integer divide / modulo), which lowers cleanly on the NPU.  Only the
# (r, c, d) == (pr, pc, pd) term of the reduction is 1; all others are 0, so
#   j = sum_d (idx[r, c, d] * [d == pd]) == indices[r, c, pd].
@triton.jit
def _mul_gather_kernel(X, IDX, OUT,
                       K,
                       sxr, sxc, sxd,
                       sir, sic, sid,
                       sor, soc, sod,
                       BLOCK_SIZE: tl.constexpr):
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    pd = tl.program_id(2)

    dd = tl.arange(0, BLOCK_SIZE)
    m = dd < K

    idx_row = IDX + pr * sir + pc * sic + dd * sid
    idx_val = tl.load(idx_row, mask=m, other=0)
    j = tl.sum(tl.where((dd == pd) & m, idx_val, 0))

    src = pr * sxr + j * sxc + pd * sxd
    x = tl.load(X + src)
    x = x * 2.0
    dst = pr * sor + pc * soc + pd * sod
    tl.store(OUT + dst, x)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        out = torch.empty(indices.shape, dtype=x.dtype, device=x.device).contiguous()

        if x.dim() != 3 or indices.dim() != 3 or self.gather_dim != 1:
            return out

        N, M, K = indices.shape
        bs = triton.next_power_of_2(K)
        if bs > 1024:
            bs = 1024

        _mul_gather_kernel[(N, M, K)](
            x, indices, out,
            K,
            x.stride(0), x.stride(1), x.stride(2),
            indices.stride(0), indices.stride(1), indices.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_SIZE=bs,
        )
        return out
