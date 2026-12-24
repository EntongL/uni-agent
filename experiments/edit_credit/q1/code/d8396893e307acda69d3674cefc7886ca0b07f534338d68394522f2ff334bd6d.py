import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lin_ln_kernel(X, W, Bias, Out, N, K, eps,
                   BK: tl.constexpr, BN: tl.constexpr):
    m = tl.program_id(0)
    acc = tl.zeros((BN,), dtype=tl.float32)
    for n0 in range(0, N, BN):
        on = n0 + tl.arange(0, BN)
        ok = tl.arange(0, BK)
        mask_k = ok < K
        w_tile = tl.load(W + on[:, None] * K + ok[None, :],
                         mask=(on < N)[:, None] & mask_k[None, :], other=0.0)
        x_row = tl.load(X + m * K + ok, mask=mask_k, other=0.0)
        acc += tl.sum(w_tile * x_row[None, :], axis=0)
        acc += tl.load(Bias + on, mask=on < N, other=0.0)
    mean = tl.sum(acc) / N
    centered = tl.where(tl.arange(0, BN) < N, acc - mean, 0.0)
    var = tl.sum(centered * centered) / N
    y = centered * tl.math.rsqrt(var + eps)
    tl.store(Out + m * N + tl.arange(0, BN), y.to(Out.dtype.element_ty),
             mask=tl.arange(0, BN) < N)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, *args):
        super().__init__()
        if len(args) == 3:
            a, b, c = args
            if isinstance(a, (tuple, list)) and len(a) == 3:
                num_layers, input_dim, hidden_dim = (int(a[0]), int(a[1]), int(a[2]))
            else:
                num_layers, input_dim, hidden_dim = int(a), int(b), int(c)
        else:
            num_layers, input_dim, hidden_dim = 3, 128, 64
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.eps = 1e-5
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
             for i in range(num_layers)}
        )

    def forward(self, x):
        x = torch.as_tensor(x)
        K0 = self.layers["layer0"].in_features
        if self.input_dim > 0 and x.numel() % self.input_dim == 0:
            M = x.numel() // self.input_dim
        elif K0 > 0 and x.numel() % K0 == 0:
            M = x.numel() // K0
        else:
            M = 1
        x = x.reshape(M, K0).contiguous()
        for layer in self.layers.values():
            N = layer.out_features
            K = layer.in_features
            out = torch.empty((M, N), dtype=x.dtype, device=x.device)
            _lin_ln_kernel[(M,)](x, layer.weight, layer.bias, out, N, K,
                                 self.eps,
                                 BK=_next_pow2(K), BN=_next_pow2(N))
            x = out
        return x
