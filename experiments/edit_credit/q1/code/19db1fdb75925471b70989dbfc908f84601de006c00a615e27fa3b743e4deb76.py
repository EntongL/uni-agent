import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mlp_layernorm_kernel(
    X0, W0, B0, W1, B1, W2, B2, Y,
    M, K, N,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NLAYERS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    for li in tl.range(0, NLAYERS):
        if li == 0:
            X = X0
            K = K
        else:
            X = Y
            K = N
        if li == 0:
            W = W0
            B = B0
        elif li == 1:
            W = W1
            B = B1
        else:
            W = W2
            B = B2

        x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
        w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in tl.range(0, K, BLOCK_K):
            a = tl.load(x_ptrs)
            b = tl.load(w_ptrs)
            acc += tl.dot(a, tl.trans(b))
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K

        bias = tl.load(B + offs_n)
        acc = acc + bias[None, :]

        # LayerNorm across the feature dim N; rows are independent.
        mean = tl.sum(acc, axis=1) / N
        diff = acc - mean[:, None]
        var = tl.sum(diff * diff, axis=1) / N
        rstd = 1.0 / tl.sqrt(var + eps)
        y = diff * rstd[:, None]

        y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
        tl.store(y_ptrs, y.to(Y.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        M, K = x.shape
        N = self.hidden_dim
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_M = min(32, M)
        BLOCK_N = min(32, N)
        BLOCK_K = min(32, K)
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _mlp_layernorm_kernel[grid](
            x,
            self.layers["layer0"].weight, self.layers["layer0"].bias,
            self.layers["layer1"].weight, self.layers["layer1"].bias,
            self.layers["layer2"].weight, self.layers["layer2"].bias,
            y,
            M, K, N, 1e-5,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            NLAYERS=self.num_layers,
        )
        return y
