import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bias_sum_seq_kernel(BIASES_FLAT, OUT, NB, NB_POW2: tl.constexpr):
    s0 = tl.zeros((), dtype=BIASES_FLAT.dtype.element_ty)
    for idx in tl.range(0, NB):
        v = tl.load(BIASES_FLAT + idx)
        s0 = s0 + v
    tl.store(OUT, s0)


@triton.jit
def _fused_linear_softplus(
    X, W, LB, TOTAL_BIAS, OUT,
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

    total_bias = tl.load(TOTAL_BIAS)

    acc = tl.zeros((BLOCK_M, NP), dtype=X.dtype.element_ty)
    for kk in tl.range(0, KP):
        km = (kk < K)
        x_col = tl.load(X + offs_m * K + kk, mask=mask_m & km, other=0.0)   # [BLOCK_M]
        w_col = tl.load(W + offs_n * K + kk, mask=n_mask & km, other=0.0)   # [NP]
        acc = x_col[:, None] * w_col[None, :] + acc

    lb = tl.load(LB + offs_n, mask=n_mask, other=0.0)                       # [NP]
    acc = acc + lb[None, :]
    acc = acc + total_bias

    # softplus(x) = max(x,0) + log(1 + exp(-|x|))  (numerically stable, matches F.softplus)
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

        W = self.linear.weight.contiguous()
        LB = self.linear.bias.contiguous()

        biases = torch.cat([b.reshape(-1) for b in self.bias_list]).to(dt).contiguous()
        NB = biases.numel()
        total_bias = torch.empty((), device=dev, dtype=dt)
        _bias_sum_seq_kernel[(1,)](biases, total_bias, NB, NB_POW2=triton.next_power_of_2(max(NB, 1)))

        out = torch.empty((M, N), device=dev, dtype=dt)
        BLOCK_M = triton.next_power_of_2(max(M, 1))
        NP = triton.next_power_of_2(max(N, 1))
        KP = triton.next_power_of_2(max(K, 1))
        grid = (triton.cdiv(M, BLOCK_M),)
        _fused_linear_softplus[grid](x.contiguous(), W, LB, total_bias, out,
                                     M, N, K,
                                     BLOCK_M=BLOCK_M, NP=NP, KP=KP)
        return out
