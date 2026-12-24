import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_layernorm_kernel(X, W, B, OUT, M, K, N, eps,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Fused Linear (X @ W^T + b) + LayerNorm over the N feature axis.

    One program computes a (BM, BN) tile of the Linear output for one row-block
    and stores the layer-normalised result directly.  Each program holds an
    entire normalisation row (N <= BN), so mean/variance need no cross-program
    reduction.
    """
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)

    row_ok = rm < M
    x_ptrs = X + rm[:, None] * K + rk[None, :]
    w_ptrs = W + rk[:, None] * N + rn[None, :]  # (BK, BN) = (k, n) slice of W
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        k_ok = rk < K
        x = tl.load(x_ptrs, mask=row_ok[:, None] & k_ok[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=k_ok[:, None], other=0.0)
        acc = tl.dot(x, w)
        x_ptrs += BK
        w_ptrs += BK * N
        rk += BK

    acc += tl.load(B + rn).to(tl.float32)[None, :]

    mean = tl.sum(acc, axis=1) / N
    xc = acc - mean[:, None]
    var = tl.sum(xc * xc, axis=1) / N
    rstd = tl.rsqrt(var + eps)
    y = xc * rstd[:, None]

    out_ptrs = OUT + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, y, mask=(rm[:, None] < M) & (rn[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )
        self.eps = 1e-5  # nn.functional.layer_norm default eps

    def forward(self, x):
        outputs = []
        for layer in self.layers.values():
            w = layer.weight  # (N, K)
            b = layer.bias    # (N,)
            M, K = x.shape
            N = w.shape[0]
            x = x.contiguous()
            w = w.contiguous()
            out = torch.empty((M, N), dtype=x.dtype, device=x.device)

            BM = 16
            BN = max(16, triton.next_power_of_2(N))
            BK = min(32, triton.next_power_of_2(K))
            grid = (triton.cdiv(M, BM),)
            _linear_layernorm_kernel[grid](
                x, w, b, out, M, K, N, self.eps,
                BM=BM, BN=BN, BK=BK,
            )
            outputs.append(out)
            x = out
        return outputs
