import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bias_sum_kernel(BIASES_FLAT, OUT, NB, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < NB
    vals = tl.load(BIASES_FLAT + offs, mask=mask, other=0.0)
    s = tl.sum(vals)
    tl.store(OUT, s)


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
    offs_k = tl.arange(0, KP)
    n_mask = offs_n < N
    k_mask = offs_k < K

    total_bias = tl.load(TOTAL_BIAS)

    # X tile: [BLOCK_M, KP]
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0.0)
    # W tile: [NP, KP]; W is [N, K]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]
    w_tile = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)

    # acc[BM, NP] = sum_k X[BM, k] * W[NP, k]
    x3 = x_tile[:, :, None]          # [BM, KP, 1]
    wt = tl.trans(w_tile)            # [KP, NP]
    wt3 = wt[None, :, :]             # [1, KP, NP]
    prod = x3 * wt3                  # [BM, KP, NP]
    acc = tl.sum(prod, axis=1)       # [BM, NP]

    # linear bias b: [N]
    lb = tl.load(LB + offs_n, mask=n_mask, other=0.0)  # [NP]
    acc = acc + lb[None, :]
    acc = acc + total_bias

    # softplus: log(1 + exp(x)), numerically stable form
    emax = tl.maximum(acc, 0.0)
    res = emax + tl.log(1.0 + tl.exp(acc - emax))

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    out_mask = mask_m[:, None] & n_mask[None, :]
    tl.store(out_ptrs, res, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_list, num_parameters):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(num_parameters)])
        self.bias_list.extend(bias_list)
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        M, K = x.shape
        N = self._out_features
        dev = x.device
        dt = x.dtype

        W = self.linear.weight.contiguous()      # [N, K]
        LB = self.linear.bias.contiguous()       # [N]

        biases = torch.cat([b.reshape(-1) for b in self.bias_list]).to(dt).contiguous()
        NB = biases.numel()
        total_bias = torch.empty((), device=dev, dtype=dt)
        _bias_sum_kernel[(1,)](biases, total_bias, NB,
                               BLOCK_SIZE=triton.next_power_of_2(max(NB, 1)))

        out = torch.empty((M, N), device=dev, dtype=dt)
        BLOCK_M = triton.next_power_of_2(max(M, 1))
        NP = triton.next_power_of_2(max(N, 1))
        KP = triton.next_power_of_2(max(K, 1))
        grid = (triton.cdiv(M, BLOCK_M),)
        _fused_linear_softplus[grid](x.contiguous(), W, LB, total_bias, out,
                                     M, N, K,
                                     BLOCK_M=BLOCK_M, NP=NP, KP=KP)
        return out
