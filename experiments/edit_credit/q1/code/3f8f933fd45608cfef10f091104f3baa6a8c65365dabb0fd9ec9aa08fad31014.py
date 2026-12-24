import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, B, OUT, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rm = tl.where(rm < M, rm, 0)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(X + rm[:, None] * K + rk[None, :])
        # W is (N, K), weight row n dot x
        b = tl.load(W + rn[:, None] * K + rk[None, :])
        acc += tl.dot(a, tl.trans(b))
    bias = tl.load(B + rn)
    acc = acc + bias[None, :]
    out = acc.to(OUT.dtype.element_ty)
    tl.store(OUT + rm[:, None] * N + rn[None, :], out)


@triton.jit
def _tan_min_kernel(X, OUT, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    y = tl.math.tan(x)
    y = tl.minimum(y, 0.5)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, input_size)

    def _linear(self, x, layer):
        M, K = x.shape
        N = layer.out_features
        x2 = x.contiguous()
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 16
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_kernel[grid](
            x2, layer.weight, layer.bias, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out

    def forward(self, x):
        x = self._linear(x, self.fc1)
        n = x.numel()
        y = torch.empty_like(x)
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _tan_min_kernel[grid](x, y, n, BLOCK=BLOCK)
        x = self._linear(y, self.fc2)
        return x
