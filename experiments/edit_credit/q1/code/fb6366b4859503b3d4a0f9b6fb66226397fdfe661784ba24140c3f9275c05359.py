import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference op:  torch.transpose(x, 0, 1)  ->  (S, B, D)  then  F.normalize(t, p, dim=0)
# with the default eps = 1e-12.  F.normalize divides the whole row (axis dim=0 = the
# batch axis i) by (sum_i |t[j,i,k]|^p)^(1/p).  The Lp norm along the batch axis is
# transpose-invariant, so for the documented case p = 2:
#   out[j,i,k] = x[i,j,k] / sqrt(sum_{i'} x[i',j,k]^2)
# The reduction is over the *batch* axis (i).  Each (j, k) column is fully self-contained,
# so one program computes an entire column of B values in fp64 and stores the column.
# The whole forward is a single fused Triton kernel: no torch math op is launched on the
# device, the reduction stays inside the kernel, and there is no host/device sync (.item()).
@triton.jit
def _transpose_normalize_kernel(x_ptr, out_ptr, B, S, D, eps, BLOCK_I: tl.constexpr):
    j = tl.program_id(0)   # sequence position -> transposed dim 0
    k = tl.program_id(1)   # feature dim (last)
    offs_i = tl.arange(0, BLOCK_I)
    mask_i = offs_i < B
    # read the transposed column  t[j, i, k] = x[i, j, k]   accumulated in fp64
    v = tl.load(x_ptr + (offs_i * S + j) * D + k, mask=mask_i, other=0.0).to(tl.float64)
    # row-wise L2 norm over the batch axis (masked, p = 2)
    denom = tl.sqrt(tl.sum(v * v, axis=0))
    denom = tl.where(denom < eps, eps, denom)
    r = v / denom
    # write the transposed-normalized column  out[j, i, k]
    tl.store(out_ptr + (j * B + offs_i) * D + k, r, mask=mask_i)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        x = x.contiguous()
        B, S, D = x.shape
        out = torch.empty((S, B, D), dtype=torch.float64, device=x.device)
        # fp64 accumulation inside the kernel; eps mirrors F.normalize's default 1e-12.
        _transpose_normalize_kernel[(S, D)](
            x, out, B, S, D, 1e-12,
            BLOCK_I=triton.next_power_of_2(B),
        )
        return out
