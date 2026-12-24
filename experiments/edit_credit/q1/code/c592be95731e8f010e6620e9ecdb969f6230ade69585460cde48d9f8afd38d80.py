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
    rows = pid_m * BM + tl.arange(0, BM)
    rmask = rows < M
    cols = pid_n * BN + tl.arange(0, BN)
    cmask = cols < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kcols = k0 + tl.arange(0, BK)
        kmask = kcols < K
        x = tl.load(x_ptr + rows[:, None] * K + kcols[None, :],
                    mask=rmask[:, None] & kmask[None, :], other=0.0)
        w = tl.load(w_ptr + cols[None, :] * K + kcols[:, None],
                    mask=cmask[None, :] & kmask[:, None], other=0.0)
        acc += tl.dot(x, w)
    bias = tl.load(b_ptr + cols, mask=cmask, other=0.0)
    y = acc + bias[None, :]
    mean = tl.sum(y, axis=1) / N
    diff = y - mean[:, None]
    var = tl.sum(diff * diff, axis=1) / N
    rstd = tl.math.rsqrt(var + 1e-5)
    out = diff * rstd[:, None]
    tl.store(out_ptr + rows[:, None] * N + cols[None, :],
             out.to(tl.float32), mask=rmask[:, None] & cmask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def _linln(self, x, layer):
        w = layer.weight
        b = layer.bias
        M = x.shape[0]
        K = x.shape[1]
        N = w.shape[0]
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM, BN, BK = 64, 64, 32
        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN)
        _linear_ln_kernel[grid](
            x, w, b, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out

    def forward(self, x):
        x = self._linln(x, self.layers["layer0"])
        x = self._linln(x, self.layers["layer1"])
        x = self._linln(x, self.layers["layer2"])
        return x
