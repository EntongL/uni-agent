import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(X, IDX, OUT,
                       M, N,
                       xS, xN, xM, xL, xK,
                       iS, iN, iM, iK,
                       total):
    # torch.gather(x, dim=1, idx):  out[i, j, k] = x[i, idx[i, j, k], k] * 2.0
    # x is 4-D (S, C, D, E) contiguous:  x[i, c, k, l] -> i*xS + c*xN + k*xL + l*xK
    # idx is 3-D (S, C2, D) contiguous:  idx[i, j, k] -> i*iS + j*iN + k*iK
    # out is 3-D (S, C2, D) contiguous:  out[i, j, k] -> i*(N*M) + j*M + k
    # All tensors addressed by their REAL strides, independent of memory layout.
    start = tl.program_id(0)
    step = tl.num_programs(0)
    for off_out in tl.range(start, total, step):
        k = off_out % M
        j = (off_out // M) % N
        i = off_out // (M * N)
        idx = tl.load(IDX + i * iS + j * iN + k * iK)
        off_x = i * xS + idx * xN + k * xL
        val = tl.load(X + off_x)
        tl.store(OUT + off_out, val * 2.0)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        # out matches the runtime indices layout (empty_like) so its numel/shape
        # match the reference's gather output; index x by its real 4-D strides.
        x = x.contiguous()
        xS, xN, xM, xL, xK = x.stride()
        iS, iN, iM, iK = indices.stride()
        M, N = indices.shape[-1], indices.shape[-2]
        out = torch.empty_like(indices, dtype=x.dtype)
        total = out.numel()
        _mul_gather_kernel[(256,)](x, indices, out, M, N,
                                   xS, xN, xM, xL, xK,
                                   iS, iN, iM, iK,
                                   total)
        return out
