import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(X, W, BIAS, O,
                        C: tl.constexpr, N: tl.constexpr,
                        BN: tl.constexpr):
    # x is integer class ids of shape [B].
    # nn.Linear(classes, embedding_dim).weight has shape [N, C] (out x in),
    # stored row-major so weight[n, c] is at linear offset n*C + c.
    #   out[b,n] = ReLU( sum_c onehot[b,c]*W[n,c] + bias[n] )
    # onehot[b,c] = 1 iff x[b]==c, so the sum collapses to W[n, x[b]] + bias[n].
    # C (num classes) is small and not a power of two, so iterate the class
    # axis with scalar selects over a power-of-two tile instead of tl.dot.
    pid_n = tl.program_id(0)
    b = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < N

    xb = tl.load(X + b)  # scalar class id for this row b

    acc = tl.zeros((BN,), dtype=tl.float32)
    for c in tl.static_range(C):
        sel = (xb == c).to(tl.float32)
        if sel:
            # weight[n, c] -> offset n*C + c
            wcol = tl.load(W + offs_n * C + c, mask=mask_n, other=0.0)
            acc += wcol
    bias = tl.load(BIAS + offs_n, mask=mask_n, other=0.0)
    acc += bias
    acc = tl.maximum(acc, tl.zeros((BN,), dtype=tl.float32))
    tl.store(O + b * N + offs_n, acc, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        # Mirror the reference parameter layout exactly (self.seq) so that
        # KernelGYM weight-sync by name maps the reference Linear onto this one.
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        C = self.seq[0].in_features
        N = self.seq[0].out_features
        out = torch.empty((B, N), device=x.device, dtype=torch.float32)
        BN = 128
        grid = (triton.cdiv(N, BN), B)
        _linear_relu_kernel[grid](
            x, self.seq[0].weight, self.seq[0].bias, out,
            C=C, N=N, BN=BN)
        return out


def get_inputs():
    batch_size = 32
    classes = 10
    return [torch.randint(0, classes, (batch_size,))]


def get_init_inputs():
    return [10, 512]
