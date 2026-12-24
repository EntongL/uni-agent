import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_forward_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, clamp_min, clamp_max,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    N: tl.constexpr, K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    m_mask = offs_m < M

    acc_out = tl.zeros((BM, K), dtype=tl.float32)
    for n0 in range(0, N, BN):
        offs_n = n0 + tl.arange(0, BN)
        h_acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            x_tile = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                             mask=m_mask[:, None], other=0.0)
            w1_tile = tl.load(w1_ptr + offs_n[:, None] * K + offs_k[None, :])
            h_acc += tl.dot(x_tile, tl.trans(w1_tile))
        b1_tile = tl.load(b1_ptr + offs_n)
        hidden_chunk = tl.maximum(h_acc + b1_tile[None, :], 0.0)
        w2_tile = tl.load(w2_ptr + tl.arange(0, K)[:, None] * N + offs_n[None, :])
        acc_out += tl.dot(hidden_chunk, tl.trans(w2_tile))

    b2_tile = tl.load(b2_ptr + tl.arange(0, K))
    result = acc_out + b2_tile[None, :]
    result = tl.minimum(tl.maximum(result, clamp_min), clamp_max)
    tl.store(out_ptr + offs_m[:, None] * K + tl.arange(0, K)[None, :],
             result, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.linear1 = module_dict["linear1"]
        self.linear2 = module_dict["linear2"]

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.in_features
        N = self.out_features
        out = torch.empty((M, K), device=x.device, dtype=torch.float32)

        BM = 64
        BN = 64
        BK = 32
        grid = ((M + BM - 1) // BM,)
        _fused_forward_kernel[grid](
            x, self.linear1.weight, self.linear1.bias,
            self.linear2.weight, self.linear2.bias, out,
            M, self.clamp_min, self.clamp_max,
            BM=BM, BN=BN, BK=BK, N=N, K=K,
        )
        return out
