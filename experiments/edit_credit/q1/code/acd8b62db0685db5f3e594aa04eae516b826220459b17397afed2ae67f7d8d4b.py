import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_linear_relu_softplus(X, W, B, OUT, M, N, K,
                                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
        # W is [N, K]; y[m,n] = sum_k x[m,k]*W[n,k] -> load W[n,k]
        w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

        x = tl.load(x_ptrs)
        w = tl.load(w_ptrs)
        acc += tl.dot(x, tl.trans(w))

    b = tl.load(B + offs_n)
    acc += b[None, :]

    # ReLU then Softplus: log(1 + exp(max(z, 0)))
    acc = tl.maximum(acc, 0.0)
    acc = tl.log(1.0 + tl.exp(acc))

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = 512
        # Keep the reference parameter names so state_dict stays aligned with
        # the reference Model (linear1.weight / linear1.bias).
        self.linear1 = nn.Linear(in_features, self.out_features)
        self.softplus = nn.Softplus()
        self._linear1 = None

    def _ensure(self):
        if self._linear1 is None:
            self._linear1 = self.linear1

    def forward(self, x):
        self._ensure()
        lin = self._linear1
        weight = lin.weight
        bias = lin.bias
        dtype = x.dtype

        M = x.shape[0]
        K = self.in_features
        N = self.out_features

        x2d = x.contiguous().view(M, K)
        out = torch.empty((M, N), dtype=dtype, device=x.device)

        BM = 64
        BN = 64
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_linear_relu_softplus[grid](x2d, weight, bias, out, M, N, K,
                                          BM=BM, BN=BN, BK=BK)
        # Reference returns the Linear-shaped tensor (M, N); keep it flat.
        return out


in_features = 128


def get_inputs():
    return [torch.randn(64, in_features)]


def get_init_inputs():
    return [in_features]
