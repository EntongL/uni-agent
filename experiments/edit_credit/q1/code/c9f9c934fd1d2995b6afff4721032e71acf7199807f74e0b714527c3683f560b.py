import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(X, W, BIAS, O,
                        C: tl.constexpr, N: tl.constexpr,
                        BN: tl.constexpr):
    # x is integer class ids of shape [B].  out[b,n] =
    #   ReLU( sum_c onehot[b,c]*W[n,c] + bias[n] )
    # onehot[b,c] = 1 if x[b]==c else 0, so the sum collapses to
    #   ReLU( W[n, x[b]] + bias[n] )
    # C is small (num classes) and not a power of two, so iterate the class
    # axis with scalar selects over a power-of-two CP tile instead of tl.dot.
    pid_n = tl.program_id(0)
    b = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < N

    xb = tl.load(X + b)  # scalar class id for this row b

    acc = tl.zeros((BN,), dtype=tl.float32)
    for c in tl.static_range(C):
        sel = (xb == c).to(tl.float32)
        if sel:
            wcol = tl.load(W + c * N + offs_n, mask=mask_n, other=0.0)
            acc += wcol
    bias = tl.load(BIAS + offs_n, mask=mask_n, other=0.0)
    acc += bias
    acc = tl.maximum(acc, tl.zeros((BN,), dtype=tl.float32))
    tl.store(O + b * N + offs_n, acc, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.lin = nn.Linear(classes, embedding_dim)
        self.act = nn.ReLU()

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        C = self.classes
        N = self.embedding_dim
        out = torch.empty((B, N), device=x.device, dtype=torch.float32)
        BN = 128
        grid = (triton.cdiv(N, BN), B)
        # one program per (n-tile, row b); b via program_id(1)
        _linear_relu_kernel[grid](
            x, self.lin.weight, self.lin.bias, out,
            C=C, N=N, BN=BN)
        return out


def get_inputs():
    batch_size = 32
    classes = 10
    return [torch.randint(0, classes, (batch_size,))]


def get_init_inputs():
    return [10, 512]
