import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_softplus(
    X, W, LB, BIASC, OUT,
    M, N, K, C,
    sp_stride_xm, sp_stride_xk,
    so_stride_om, so_stride_on,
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

    mk2 = (mask_m[:, None] & mask_k[None, :])
    nk2 = (mask_n[:, None] & mask_k[None, :])
    # xk: [BM, BK], wk: [BN, BK]
    xk = tl.load(X + offs_m[:, None] * sp_stride_xm + offs_k[None, :] * sp_stride_xk,
                 mask=mk2, other=0.0)
    wk = tl.load(W + offs_n[:, None] * sp_stride_xm + offs_k[None, :] * sp_stride_xk,
                 mask=nk2, other=0.0)
    prod = xk[:, :, None] * wk[None, :, :]  # [BM, BK, BN]
    acc = tl.sum(prod, axis=1)  # [BM, BN]

    lb = tl.load(LB + offs_n, mask=mask_n, other=0.0)  # [BN]

    # sum scalar biases
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    bc = tl.load(BIASC + offs_c, mask=mask_c, other=0.0)
    tot = tl.sum(bc, axis=0)  # scalar

    val = acc + lb[None, :] + tot
    # softplus with threshold=20 to match F.softplus
    ex = tl.exp(val)
    sp = tl.log(1.0 + ex)
    sp = tl.where(val > 20.0, val, sp)

    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    optr = OUT + offs_m[:, None] * so_stride_om + offs_n[None, :] * so_stride_on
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
            K, 1,
            N, 1,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            BLOCK_C=BLOCK_C,
        )
        return out
