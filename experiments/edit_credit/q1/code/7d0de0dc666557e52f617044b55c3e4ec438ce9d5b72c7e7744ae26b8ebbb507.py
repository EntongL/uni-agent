import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lin_ln_kernel(X, W, Bias, Out, N, K, eps,
                   BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
                   BLOCK_N: tl.constexpr):
    # One program handles one output row.  No tl.dot: the linear is a
    # row-parallel GEMM, then LayerNorm (unit scale/shift) over the full row.
    m = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        # weight tile: [BLOCK_K, BLOCK_N]
        w_tile = tl.load(W + offs_n[:, None] * K + offs_k[None, :],
                         mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        x_row = tl.load(X + m * K + offs_k, mask=mask_k, other=0.0)
        acc += tl.sum(w_tile * x_row[None, :], axis=0)
        acc += tl.load(Bias + offs_n, mask=mask_n, other=0.0)
    mean = tl.sum(acc) / N
    centered = tl.where(tl.arange(0, BLOCK_N) < N, acc - mean, 0.0)
    var = tl.sum(centered * centered) / N
    y = centered * tl.math.rsqrt(var + eps)
    tl.store(Out + m * N + tl.arange(0, BLOCK_N),
             y.to(Out.dtype.element_ty),
             mask=tl.arange(0, BLOCK_N) < N)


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
        first_in = self.layers[f"layer0"].in_features
        if x.numel() % first_in == 0:
            rows = x.numel() // first_in
        else:
            rows = 1
        x = x.reshape(rows, first_in).contiguous()
        M = x.shape[0]
        for layer in self.layers.values():
            N = layer.out_features
            K = layer.in_features
            out = torch.empty((M, N), dtype=x.dtype, device=x.device)
            _lin_ln_kernel[(M,)](x, layer.weight, layer.bias, out, N, K,
                                 self.eps,
                                 BLOCK_M=1,
                                 BLOCK_K=_next_pow2(K),
                                 BLOCK_N=_next_pow2(N))
            x = out
        return x
