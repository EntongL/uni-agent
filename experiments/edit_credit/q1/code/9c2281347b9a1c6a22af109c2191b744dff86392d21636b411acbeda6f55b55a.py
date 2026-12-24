import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_ln_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_start = pid_m * BM
    n_start = pid_n * BN
    m_offs = m_start + tl.arange(0, BM)
    n_offs = n_start + tl.arange(0, BN)
    m_mask = m_offs < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_offs = k0 + tl.arange(0, BK)
        k_mask = k_offs < K
        x_tile = tl.load(
            x_ptr + m_offs[:, None] * K + k_offs[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        w_tile = tl.load(
            w_ptr + n_offs[None, :] * K + k_offs[:, None],
            mask=k_mask[:, None] & (n_offs < N)[None, :],
            other=0.0,
        )
        acc += tl.dot(x_tile, w_tile)

    b_tile = tl.load(b_ptr + n_offs, mask=n_offs < N, other=0.0)
    result = acc + b_tile[None, :]

    # row-wise layer norm over the full N columns (N == BN, single n-block)
    row_sum = tl.sum(result, axis=1)
    mean = row_sum / N
    diff = result - mean[:, None]
    var = tl.sum(diff * diff, axis=1) / N
    rstd = tl.math.rsqrt(var + 1e-5)
    normed = diff * rstd[:, None]

    out_offs = m_offs[:, None] * N + n_offs[None, :]
    tl.store(
        out_ptr + out_offs,
        normed.to(out_ptr.dtype.element_ty),
        mask=m_mask[:, None] & (n_offs < N)[None, :],
    )


def _linear_ln(x, w, b):
    M, K = x.shape
    N = w.shape[0]
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    BM = 16
    BN = N
    BK = 32
    grid = (M // BM, N // BN)
    _linear_ln_kernel[grid](
        x, w, b, out,
        M, N, K,
        BM=BM, BN=BN, BK=BK,
        num_warps=4,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        x = _linear_ln(x, self.layers["layer0"].weight, self.layers["layer0"].bias)
        x = _linear_ln(x, self.layers["layer1"].weight, self.layers["layer1"].bias)
        x = _linear_ln(x, self.layers["layer2"].weight, self.layers["layer2"].bias)
        return x
