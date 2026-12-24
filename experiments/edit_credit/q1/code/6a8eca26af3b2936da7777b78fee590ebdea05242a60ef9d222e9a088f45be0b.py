import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.where(x < 0, x * 0.01, x)
    tl.store(Y + offs, y, mask=mask)


@triton.jit
def _bn_eval_kernel(X, RM, RV, W, B, Y, C, AFFINE: tl.constexpr,
                    BLOCK_SIZE: tl.constexpr):
    # Eval-mode BatchNorm1d: y = (x - running_mean) / sqrt(running_var + eps)
    # then affine (weight, bias). eps = 1e-5.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    N = tl.num_programs(0) * BLOCK_SIZE
    mask = offs < N
    c = offs % C
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    rm = tl.load(RM + c, mask=mask, other=0.0)
    rv = tl.load(RV + c, mask=mask, other=1.0)
    rstd = 1.0 / tl.sqrt(rv + 1e-5)
    xn = (x - rm) * rstd
    if AFFINE:
        w = tl.load(W + c, mask=mask, other=1.0)
        b = tl.load(B + c, mask=mask, other=0.0)
        y = xn * w + b
    else:
        y = xn
    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, scaling_factor, affine=True):
        super().__init__()
        self.in_features = in_features
        self.scaling_factor = scaling_factor
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))
        self.register_buffer("running_mean", torch.zeros(in_features))
        self.register_buffer("running_var", torch.ones(in_features))
        self.num_batches_tracked = torch.tensor(0, dtype=torch.int64)

    def forward(self, x):
        x = x.contiguous()
        C = self.in_features
        N = x.numel() // C

        y = torch.empty_like(x)
        _leaky_relu_kernel[(triton.cdiv(N, 256),)](x, y, N, BLOCK_SIZE=256)

        out = torch.empty_like(x)
        _bn_eval_kernel[(triton.cdiv(N, 256),)](
            y, self.running_mean, self.running_var, self.weight, self.bias,
            out, C, AFFINE=self.affine, BLOCK_SIZE=256)
        return out
