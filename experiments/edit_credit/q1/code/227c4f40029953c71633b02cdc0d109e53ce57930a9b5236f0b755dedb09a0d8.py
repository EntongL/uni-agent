import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_softplus_kernel(X, W, B, OUT,
                                 M, N, K,
                                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + (offs_m[:, None] * K) + offs_k[None, :]
    w_ptrs = W + (offs_n[None, :] * K) + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _k in range(0, K, BK):
        x = tl.load(x_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)
        w = tl.load(w_ptrs, mask=(offs_n[None, :] < N) & (offs_k[:, None] < K), other=0.0)
        acc = tl.dot(x, w, acc)
        x_ptrs += BK
        w_ptrs += BK

    b = tl.load(B + offs_n, mask=offs_n < N, other=0.0)
    acc = acc + b[None, :]

    # ReLU (maximum with 0) then Softplus: softplus(x) = log1p(exp(x))
    relu = tl.maximum(acc, 0.0)
    sp = tl.log(1.0 + tl.exp(relu))

    out_ptrs = OUT + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, sp, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, in_features, _weight=None, _bias=None):
        super().__init__()
        self.out_features = 512
        if _weight is not None and _bias is not None:
            self.register_buffer('weight', _weight.detach().clone())
            self.register_buffer('bias', _bias.detach().clone())
        else:
            self.weight = nn.Parameter(torch.empty(512, in_features, dtype=torch.float32))
            self.bias = nn.Parameter(torch.empty(512, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
            bound = 1.0 / (in_features ** 0.5)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        x2 = x.contiguous()
        w = self.weight
        b = self.bias
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(max(1, M)), 64)
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_relu_softplus_kernel[grid](
            x2, w, b, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out


def _make_model(init_inputs, inputs):
    model = ModelNew(*init_inputs)
    return model
