import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_reduce_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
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
def _bias_gelu_kernel(any_ptr, bias_ptr, out_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    b = tl.load(bias_ptr + pid)
    a = tl.load(any_ptr + pid).to(tl.float32)
    x = a + b
    # PyTorch nn.GELU() default is the tanh approximation:
    # 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    gelu = 0.5 * x * (1.0 + tl.sigmoid(2.0 * inner))
    tl.store(out_ptr + pid, gelu.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        B, N = x.shape
        x32 = x.float()
        any_out = torch.empty(B, dtype=torch.int8, device=x.device)
        BLOCK = 1024
        _any_reduce_kernel[(B,)](x32, any_out, N, BLOCK_SIZE=BLOCK)
        out = torch.empty(B, 1, dtype=x32.dtype, device=x.device)
        _bias_gelu_kernel[(B,)](any_out, self.bias, out, BLOCK=1)
        return out
