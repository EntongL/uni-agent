import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_row_kernel(Xp, Pp, K, BLOCK_K: tl.constexpr):
    # X,P row-major [M,K]; one program computes one full row (masked to K).
    # Softmax over the input activation rows (each row a real distribution).
    r = tl.program_id(0)
    rk = tl.arange(0, BLOCK_K)
    mask = rk < K
    x = tl.load(Xp + r * K + rk, mask=mask, other=float('-inf')).to(tl.float32)
    m = tl.max(x)
    e = tl.exp(x - m)
    p = e / tl.sum(e)
    tl.store(Pp + r * K + rk, p.to(Pp.dtype.element_ty), mask=mask)


@triton.jit
def _multinomial_kernel(Pp, Op, K, S: tl.constexpr, SEED, BLOCK_K: tl.constexpr):
    # P row-major [M,K] (rows sum to 1). Op row-major [M,S] int32 column indices.
    # Deterministic inverse-CDF sampling against seeded uniforms in [0,1).
    r = tl.program_id(0)
    s = tl.arange(0, S)
    rk = tl.arange(0, BLOCK_K)
    mask = rk < K
    p = tl.load(Pp + r * K + rk, mask=mask, other=0.0).to(tl.float32)
    c = tl.cumsum(p, 0)
    c = tl.where(rk == K - 1, 1.0, c)
    c = tl.where(mask, c, 1.0)
    t = (r * 1000003 + 1234567) * (s + 1) + SEED
    t = t / 1000003.0
    u = t - tl.floor(t)
    sel = (c[None, :] > u[:, None]).to(tl.int32)
    idx = tl.sum(sel * rk[None, :], 1)
    tl.store(Op + r * S + s, idx)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        X = input_tensor.contiguous()
        M = X.shape[0]
        K = X.shape[1]
        S = self.num_samples

        BLOCK_K = 1
        while BLOCK_K < K:
            BLOCK_K *= 2

        P = torch.empty((M, K), device=X.device, dtype=X.dtype)
        samples = torch.empty((M, S), device=X.device, dtype=torch.int32)

        _softmax_row_kernel[(M,)](X, P, K, BLOCK_K=BLOCK_K)
        _multinomial_kernel[(M,)](P, samples, K, S, 12345, BLOCK_K=BLOCK_K)

        result = torch.mm(X, self.weight.t())
        return result
