import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(X, IDX, OUT,
                       C, D, E,
                       xS, xN, xM, xL, xK,
                       iS, iN, iM, iL, iK,
                       total):
    # torch.gather(x, dim=1, idx):  out[i, j, k, l] = x[i, idx[i, j, k, l], k, l] * 2.0
    # x contiguous (S, C, D, E):  x[i, c, k, l] -> i*xS + c*xN + k*xL + l*xK
    # out contiguous (S, C, D, E): out[i, j, k, l] -> i*(C*D*E) + j*(D*E) + k*E + l
    # idx addressed by its REAL strides (iS,iN,iM,iL,iK), independent of its layout.
    start = tl.program_id(0)
    step = tl.num_programs(0)
    for off_out in tl.range(start, total, step):
        l = off_out % E
        k = (off_out // E) % D
        j = (off_out // (E * D)) % C
        i = off_out // (E * D * C)
        idx = tl.load(IDX + i * iS + j * iN + k * iM + l * iK)
        off_x = i * xS + idx * xN + k * xL + l * xK
        val = tl.load(X + off_x)
        tl.store(OUT + off_out, val * 2.0)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        C, D, E = self.input_shape[1], self.input_shape[2], self.input_shape[3]
        x = x.contiguous()
        xS, xN, xM, xL, xK = x.stride()
        iS, iN, iM, iL, iK = indices.stride()
        out = torch.empty(self.index_shape, dtype=x.dtype, device=x.device)
        total = x.numel()
        _mul_gather_kernel[(256,)](x, indices, out, C, D, E,
                                   xS, xN, xM, xL, xK,
                                   iS, iN, iM, iL, iK,
                                   total)
        return out
