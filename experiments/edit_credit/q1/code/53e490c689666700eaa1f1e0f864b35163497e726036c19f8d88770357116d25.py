import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_softplus(
    X, W, LB, BIASC, OUT,
    M, N, K, C,
    KX, KWn,  # x stride m = K, w: row n stride = K
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    # xk: [BM, BK], xk[m, k] = X[m, k]
    mk2 = (mask_m[:, None]) & (mask_k[None, :])
    xk = tl.load(X + offs_m[:, None] * KX + offs_k[None, :],
                 mask=mk2, other=0.0)
    # wkt: [BK, BN], wkt[k, n] = W[n, k]  (W row-major [N, K], W[n,k] at n*K + k)
    nk2t = (mask_k[:, None]) & (mask_n[None, :])
    wkt = tl.load(W + offs_k[:, None] + offs_n[None, :] * KWn,
                  mask=nk2t, other=0.0)
    prod = xk[:, :, None] * wkt[None, :, :]  # [BM, BK, BN]
    acc = tl.sum(prod, axis=1)  # [BM, BN]

    lb = tl.load(LB + offs_n, mask=mask_n, other=0.0)  # [BN]

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    bc = tl.load(BIASC + offs_c, mask=mask_c, other=0.0)
    tot = tl.sum(bc, axis=0)  # scalar

    val = acc + lb[None, :] + tot
    ex = tl.exp(val)
    sp = tl.log(1.0 + ex)
    sp = tl.where(val > 20.0, val, sp)

    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    optr = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(optr, sp, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_list, num_parameters):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(num_parameters)])
        self.bias_list.extend(bias_list)
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self._out_features
        W = self.linear.weight  # [N, K]
        LB = self.linear.bias  # [N]
        C = len(self.bias_list)
        BIASC = torch.cat([b.reshape(1) for b in self.bias_list]).contiguous()

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_K = max(triton.next_power_of_2(K), 2)
        BLOCK_C = max(triton.next_power_of_2(C), 2)
        BLOCK_M = min(max(triton.next_power_of_2(M), 2), 32)
        BLOCK_N = min(max(triton.next_power_of_2(N), 2), 32)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_linear_softplus[grid](
            x, W, LB, BIASC, out,
            M, N, K, C,
            K, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            BLOCK_C=BLOCK_C,
        )
        return out
