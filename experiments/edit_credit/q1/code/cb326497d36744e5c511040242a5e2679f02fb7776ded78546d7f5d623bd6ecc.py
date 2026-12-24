import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_affine_kernel(
    X, W, B, O,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # out[oi] = sum_k X[k] * sign(W[k]) + sign(B[oi])
    # Each program handles one output index oi; loops the k-axis in tiles.
    oi = tl.program_id(0)
    b = tl.load(B + oi)
    sign_b = tl.where(b > 0, 1.0, tl.where(b < 0, -1.0, 0.0))
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for start in tl.range(0, N, BLOCK_SIZE):
        offs_k = start + tl.arange(0, BLOCK_SIZE)
        mask_k = offs_k < N
        x = tl.load(X + offs_k, mask=mask_k, other=0.0)
        w = tl.load(W + offs_k, mask=mask_k, other=0.0)
        sign_w = tl.where(w > 0, 1.0, tl.where(w < 0, -1.0, 0.0))
        acc += x * sign_w
    val = tl.sum(acc, axis=0)
    out = val + sign_b
    tl.store(O + oi, out)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(input_size, requires_grad=True)),
                "bias": nn.Parameter(torch.randn(input_size, requires_grad=True)),
            }
        )

    def forward(self, x):
        weight = self.param_dict["weight"]
        bias = self.param_dict["bias"]
        n = x.shape[0]
        out = torch.empty_like(x, dtype=torch.float32)
        BLOCK_SIZE = 64
        _sign_affine_kernel[(n,)](x, weight, bias, out, N=n, BLOCK_SIZE=BLOCK_SIZE)
        return out
