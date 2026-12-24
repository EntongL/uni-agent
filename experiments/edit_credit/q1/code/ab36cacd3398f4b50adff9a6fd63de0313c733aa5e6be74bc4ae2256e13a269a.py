import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _double_sigmoid_kernel(
    X_ptr, Y_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X_ptr + row * N + offs, mask=mask).to(tl.float32)
    s = tl.sigmoid(x)
    s = tl.sigmoid(s)
    tl.store(Y_ptr + row * N + offs, s.to(Y_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        lin = self.linear(x)
        M, N = lin.shape
        Y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _double_sigmoid_kernel[(M,)](lin, Y, N, BLOCK_N=BLOCK_N)
        return Y
