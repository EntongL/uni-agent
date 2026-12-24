import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mlp_ln_kernel(
    x_ptr,        # [M, input_dim]  input
    w0_ptr, w1_ptr, w2_ptr,   # [N, K]  per-layer nn.Linear weights
    b0_ptr, b1_ptr, b2_ptr,   # [N]     per-layer biases
    y_ptr,        # [M, hidden_dim]  output
    M, N,
    K0: tl.constexpr,
    K1: tl.constexpr,
    K2: tl.constexpr,
    N_LAYERS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)

    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for l in tl.static_range(N_LAYERS):
        if l == 0:
            xk = tl.load(x_ptr + row * K0 + offs_k, mask=offs_k < K0, other=0.0)
            wk = tl.load(w0_ptr + offs_n[:, None] * K0 + offs_k[None, :],
                         mask=(offs_k[None, :] < K0) & n_mask[:, None], other=0.0)
            acc = tl.sum(wk * xk[None, :], axis=1)
            acc += tl.load(b0_ptr + offs_n, mask=n_mask, other=0.0)
        elif l == 1:
            xk = tl.load(x_ptr + row * K1 + offs_k, mask=offs_k < K1, other=0.0)
            wk = tl.load(w1_ptr + offs_n[:, None] * K1 + offs_k[None, :],
                         mask=(offs_k[None, :] < K1) & n_mask[:, None], other=0.0)
            acc = tl.sum(wk * xk[None, :], axis=1)
            acc += tl.load(b1_ptr + offs_n, mask=n_mask, other=0.0)
        else:
            xk = tl.load(x_ptr + row * K2 + offs_k, mask=offs_k < K2, other=0.0)
            wk = tl.load(w2_ptr + offs_n[:, None] * K2 + offs_k[None, :],
                         mask=(offs_k[None, :] < K2) & n_mask[:, None], other=0.0)
            acc = tl.sum(wk * xk[None, :], axis=1)
            acc += tl.load(b2_ptr + offs_n, mask=n_mask, other=0.0)

        # LayerNorm over the feature dimension (matches F.layer_norm(x, x.shape[1:])).
        mean = tl.sum(acc) / N
        centered = acc - mean
        var = tl.sum(centered * centered) / N
        rstd = 1.0 / tl.sqrt(var + 1e-5)
        acc = centered * rstd

    tl.store(y_ptr + row * N + offs_n, acc.to(y_ptr.dtype.element_ty), mask=n_mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

    def forward(self, x):
        M = x.shape[0]
        H = self.hidden_dim
        K0 = self.input_dim
        K1 = H
        K2 = H
        y = torch.empty((M, H), dtype=x.dtype, device=x.device)
        _mlp_ln_kernel[(M,)](
            x,
            self.layers["layer0"].weight, self.layers["layer1"].weight, self.layers["layer2"].weight,
            self.layers["layer0"].bias, self.layers["layer1"].bias, self.layers["layer2"].bias,
            y,
            M, H,
            K0=K0, K1=K1, K2=K2,
            N_LAYERS=self.num_layers,
            BLOCK_K=_next_pow2(max(K0, K1, K2)),
            BLOCK_N=_next_pow2(H),
        )
        return y
