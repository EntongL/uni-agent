import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(
    X_ptr,
    Y_ptr,
    eps,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = X_ptr + row * N
    out_base = Y_ptr + row * N

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, N, BLOCK_SIZE):
        idx = start + tl.arange(0, BLOCK_SIZE)
        mask = idx < N
        x = tl.load(base + idx, mask=mask, other=0.0)
        x = x * x
        acc += x
        acc2 += x * x

    mean = tl.sum(acc) / N
    var = tl.sum(acc2) / N - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    for start in range(0, N, BLOCK_SIZE):
        idx = start + tl.arange(0, BLOCK_SIZE)
        mask = idx < N
        x = tl.load(base + idx, mask=mask, other=0.0)
        x = x * x
        y = (x - mean) * rstd
        tl.store(out_base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = self.in_features
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _square_layernorm_kernel[grid](
            x, y,
            self.layer_norm_eps,
            N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
