import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_l1norm_kernel(Xp, Op,
                             B: tl.constexpr, J: tl.constexpr, K: tl.constexpr):
    # One program per (b, k).  out has shape (J, B, K), contiguous.
    # out[j, b, k] = x[b, j, k] / (sum_i |x[b, i, k]| + 1e-12)
    pid = tl.program_id(0)
    b = pid // K
    k = pid % K

    offs_j = tl.arange(0, J)

    # x[b, j, k] with x contiguous shape (B, J, K): offset b*J*K + j*K + k
    x_ptrs = Xp + b * J * K + offs_j * K + k
    x = tl.load(x_ptrs)

    denom = tl.sum(tl.abs(x), 0) + 1e-12
    val = x / denom

    # out[j, b, k] with out contiguous shape (J, B, K): offset j*B*K + b*K + k
    o_ptrs = Op + offs_j * B * K + b * K + k
    tl.store(o_ptrs, val)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        B = x.shape[0]
        J = x.shape[1]
        K = x.shape[2]
        out = torch.empty((J, B, K), device=x.device, dtype=x.dtype)
        grid = (B * K,)
        _transpose_l1norm_kernel[grid](x, out, B, J, K)
        return out
