import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_2d_kernel(Xp, Op, R, C, BLOCK_N: tl.constexpr,
                                BLOCK_M: tl.constexpr):
    # X is (R, C); Op is (C, R).
    # out[i, j] = sum_{k=0..j} X[k, i]
    #   (transpose(x,0,1) then cumsum along axis 1)
    pid_i = tl.program_id(0)
    offs_i = pid_i * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_N)
    Xoff = Xp + offs_k[:, None] * C + offs_i[None, :]   # (BLOCK_N, BLOCK_M)
    Xv = tl.load(Xoff)
    S = tl.cumsum(Xv, axis=0)                            # axis 0 == k
    Opoff = Op + offs_i[:, None] * R + offs_k[None, :]   # (BLOCK_M, BLOCK_N)
    tl.store(Opoff, tl.trans(S))


def _transpose_cumsum(x, dim1, dim2):
    # Generic contract: cumsum(transpose(x, dim1, dim2), dim=dim2)
    if x.dim() == 2:
        x2 = x
        d1, d2 = dim1, dim2
        if d1 < 0:
            d1 += 2
        if d2 < 0:
            d2 += 2
        if (d1, d2) in ((0, 1), (1, 0)):
            R, C = x2.shape
            out = torch.empty((C, R), device=x2.device, dtype=x2.dtype)
            BLOCK_M = 32
            BLOCK_N = min(triton.next_power_of_2(R), 256)
            grid = (triton.cdiv(C, BLOCK_M),)
            _transpose_cumsum_2d_kernel[grid](x2, out, R, C,
                                              BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)
            return out
    # Non-2D / non-transposable-edge: mirror the reference exactly.
    xt = torch.transpose(x, dim1, dim2)
    return torch.cumsum(xt, dim=dim2)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        return _transpose_cumsum(x, self.dim1, self.dim2)
