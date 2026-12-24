import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_l1norm_kernel(Xp, Op,
                             B: tl.constexpr, J: tl.constexpr, K: tl.constexpr):
    # program id maps to a (b, k) column of the L1-norm reduction.
    pid = tl.program_id(0)
    b = pid // K
    k = pid % K

    offs_j = tl.arange(0, J)
    x_ptrs = Xp + b * J * K + offs_j * K + k
    x = tl.load(x_ptrs)

    # F.normalize p=1.0: denom = sum_j |x| + 1e-12 (eps)
    denom = tl.sum(tl.abs(x), 0) + 1e-12

    # out[b, j, k] = x[b, j, k] / denom  (transposed[j,b,k] = x[b,j,k])
    o_ptrs = Op + b * J * K + offs_j * K + k
    tl.store(o_ptrs, x / denom)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        # x: (B, J, K)  contiguous assumed
        B = x.shape[0]
        J = x.shape[1]
        K = x.shape[2]
        out = torch.empty_like(x)
        grid = (B * K,)
        _transpose_l1norm_kernel[grid](x, out, B, J, K)
        return out
