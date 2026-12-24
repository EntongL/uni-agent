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
    row = tl.program_id(0)
    if row >= M:
        return
    cols = tl.arange(0, BN)
    mask = cols < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kcols = k0 + tl.arange(0, BK)
        kmask = kcols < K
        x = tl.load(x_ptr + row * K + kcols, mask=kmask, other=0.0)
        w = tl.load(w_ptr + cols[None, :] * K + kcols[:, None],
                    mask=kmask[:, None] & mask[None, :], other=0.0)
        acc += tl.sum(x[:, None] * w, axis=0)
    bias = tl.load(b_ptr + cols, mask=mask, other=0.0)
    y = acc + bias
    mean = tl.sum(y, axis=0) / N
    diff = y - mean
    var = tl.sum(diff * diff, axis=0) / N
    rstd = tl.math.rsqrt(var + 1e-5)
    out = diff * rstd
    tl.store(out_ptr + row * N + cols, out.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def _apply(self, x, layer):
        w = layer.weight
        b = layer.bias
        M = x.shape[0]
        K = x.shape[1]
        N = w.shape[0]
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        grid = (M,)
        _linear_ln_kernel[grid](
            x, w, b, out, M, N, K,
            BM=1, BN=64, BK=64,
        )
        return out

    def forward(self, x):
        x = self._apply(x, self.layers["layer0"])
        x = self._apply(x, self.layers["layer1"])
        x = self._apply(x, self.layers["layer2"])
        return x
