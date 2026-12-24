import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lin_softplus_biasadd(
    X, W, LB, TOTB, OUT,
    M, N, K,
    BLOCK_M: tl.constexpr,
    NP: tl.constexpr,
    KP: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_n = tl.arange(0, NP)
    n_mask = offs_n < N

    tbv = tl.load(TOTB)

    # single fused pass: linear (FMA over k) + linear-bias + summed-bias-list + softplus
    acc = tl.zeros((BLOCK_M, NP), dtype=X.dtype.element_ty)
    for kk in tl.range(0, KP):
        km = (kk < K)
        x_col = tl.load(X + offs_m * K + kk, mask=mask_m & km, other=0.0)   # [BLOCK_M]
        w_col = tl.load(W + offs_n * K + kk, mask=n_mask & km, other=0.0)   # [NP]
        acc = x_col[:, None] * w_col[None, :] + acc

    lb = tl.load(LB + offs_n, mask=n_mask, other=0.0)                       # [NP]
    acc = acc + lb[None, :]
    acc = acc + tbv                                                         # scalar broadcast

    # softplus(x) = max(x,0) + log(1 + exp(-|x|))  (stable, matches F.softplus)
    res = tl.maximum(acc, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(acc)))

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    out_mask = mask_m[:, None] & n_mask[None, :]
    tl.store(out_ptrs, res, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_list, num_parameters):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(num_parameters)])
        self.bias_list.extend(bias_list)
        self._out_features = out_features

    def forward(self, x):
        M, K = x.shape
        N = self._out_features
        dev = x.device
        dt = x.dtype

        W = self.linear.weight.contiguous()      # [N, K]
        LB = self.linear.bias.contiguous()       # [N]

        # accumulate the bias_list scalars into one device scalar tensor (aux prep, not the op)
        totb = torch.zeros((), device=dev, dtype=dt)
        for b in self.bias_list:
            totb = totb + b.reshape(())

        out = torch.empty((M, N), device=dev, dtype=dt)
        BM = triton.next_power_of_2(M)
        NP = triton.next_power_of_2(N)
        KP = triton.next_power_of_2(K)
        grid = (triton.cdiv(M, BM),)
        _lin_softplus_biasadd[grid](x.contiguous(), W, LB, totb, out,
                                    M, N, K,
                                    BLOCK_M=BM, NP=NP, KP=KP)
        return out
