import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(X, IDX, OUT,
                       C, D,
                       xS, xT, xC, xK,
                       iS, iT, iC, iK,
                       total):
    # torch.gather(x, dim=1, idx):  out[i, j, k] = x[i, idx[i, j, k], k] * 2.0
    # x contiguous (B, C, D):  x[i, c, k] -> i*(C*D) + c*D + k
    # out contiguous (B, C2, D): out[i, j, k] -> i*(C2*D) + j*D + k
    # idx addressed by its REAL strides (iS,iT,iC,iK), independent of its layout.
    start = tl.program_id(0)
    step = tl.num_programs(0)
    for off_out in tl.range(start, total, step):
        k = off_out % D
        m = off_out // D
        j = m % C
        i = m // C
        idx = tl.load(IDX + i * iS + j * iT + k * iK)
        off_x = i * xS + idx * xC + k * xK
        val = tl.load(X + off_x)
        tl.store(OUT + off_out, val * 2.0)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        B, C, D = self.input_shape[0], self.input_shape[1], self.input_shape[2]
        # x is contiguous (B, C, D); out is plain contiguous (B, C2, D).
        x = x.contiguous()
        xS, xC, xK = x.stride()
        iS, iT, iK = indices.stride()
        out = torch.empty(self.index_shape, dtype=x.dtype, device=x.device)
        total = x.numel()
        _mul_gather_kernel[(256,)](x, indices, out, C, D,
                                   xS, xC, xK,
                                   iS, iT, iK,
                                   total)
        return out
