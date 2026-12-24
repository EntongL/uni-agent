import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_mlp_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N, K, P,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    BP: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_p = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    m_mask = offs_m < M

    # out = (x @ w1.T + b1) @ w2.T + b2, computed per (BM, BP) output tile.
    # For each hidden n-slice, recompute that hidden tile then contribute to out.
    offs_p = pid_p * BP + tl.arange(0, BP)
    p_mask = offs_p < P
    out_acc = tl.zeros((BM, BP), dtype=tl.float32)
    for n0 in range(0, N, BN):
        offs_n = n0 + tl.arange(0, BN)
        ht = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            k_mask = offs_k < K
            aa = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            bb = tl.load(w1_ptr + offs_n[:, None] * K + offs_k[None, :],
                         mask=k_mask[None, :], other=0.0)
            ht += tl.dot(aa, tl.trans(bb))
        b1_tile = tl.load(b1_ptr + offs_n)
        ht = ht + b1_tile[None, :]
        c = tl.load(w2_ptr + offs_p[:, None] * N + offs_n[None, :],
                    mask=p_mask[:, None], other=0.0)
        out_acc += tl.dot(ht, tl.trans(c))
    bias2 = tl.load(b2_ptr + offs_p, mask=p_mask, other=0.0)
    result = out_acc + bias2[None, :]
    tl.store(out_ptr + offs_m[:, None] * P + offs_p[None, :],
             result, mask=m_mask[:, None] & p_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.input_features = input_features
        self.hidden_features = hidden_features
        self.output_features = output_features
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.input_features
        N = self.hidden_features
        P = self.output_features
        out = torch.empty((M, P), device=x.device, dtype=torch.float32)
        BM = 64
        BN = 64
        BK = 32
        BP = 64
        grid = ((M + BM - 1) // BM, (P + BP - 1) // BP)
        _fused_mlp_kernel[grid](
            x, self.weight1, self.bias1, self.weight2, self.bias2, out,
            M, N, K, P,
            BM=BM, BN=BN, BK=BK, BP=BP,
        )
        return out
