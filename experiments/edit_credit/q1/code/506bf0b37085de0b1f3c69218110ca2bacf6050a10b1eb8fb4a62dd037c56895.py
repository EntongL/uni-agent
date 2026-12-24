import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_reduce_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    # One program per row: reduce torch.any(x, dim=1) -> bool (1 if any nonzero).
    # Exact predicate (x != 0), so dtype-independent; input read as fp64.
    pid = tl.program_id(0)
    base = x_ptr + pid * n
    acc = tl.zeros((), dtype=tl.int32)
    for start in range(0, n, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n
        v = tl.load(base + offs, mask=mask, other=0.0)
        nz = tl.where(v != 0, 1, 0).to(tl.int32)
        acc += tl.sum(nz)
    out = tl.where(acc > 0, 1, 0).to(tl.int8)
    tl.store(out_ptr + pid, out)


@triton.jit
def _bias_gelu_kernel(any_ptr, bias_ptr, out_ptr):
    # out[pid] = GELU( any[pid] + bias ) computed in fp64 to match the reference
    # (nn.GELU() runs at the platform default precision). self.bias is a 1-D
    # parameter of shape (1,); broadcast the single scalar bias_ptr + 0.
    pid = tl.program_id(0)
    b = tl.load(bias_ptr).to(tl.float64)          # scalar: single (1,) element
    a = tl.load(any_ptr + pid).to(tl.float64)
    x = a + b
    # GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))  == F.gelu(x)
    gelu = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
    tl.store(out_ptr + pid, gelu.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        B, N = x.shape
        x64 = x.double()  # compute in fp64 to match reference precision
        any_out = torch.empty(B, dtype=torch.int8, device=x.device)
        BLOCK = 1024
        _any_reduce_kernel[(B,)](x64, any_out, N, BLOCK_SIZE=BLOCK)
        out = torch.empty(B, 1, dtype=torch.float32, device=x.device)
        _bias_gelu_kernel[(B,)](any_out, self.bias, out)
        return out
