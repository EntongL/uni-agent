import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                  M, N1, N2,
                  clamp_min, clamp_max,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N1 // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M

    # First linear: h = relu(x @ w1^T + b1)   x:(M,N2) w1:(N1,N2) h:(M,N1)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, N2, BK):
        offs_k = k0 + tl.arange(0, BK)
        x_tile = tl.load(x_ptr + offs_m[:, None] * N2 + offs_k[None, :],
                         mask=m_mask[:, None], other=0.0)
        w1_tile = tl.load(w1_ptr + offs_n[None, :] * N2 + offs_k[:, None])
        acc += tl.dot(x_tile, w1_tile)

    b1 = tl.load(b1_ptr + offs_n)
    h = tl.maximum(acc + b1[None, :], 0.0)

    # Second linear: out = clamp(h @ w2^T + b2)   w2:(N2,N1) out:(M,N2)
    for k0 in range(0, N2, BK):
        offs_k = k0 + tl.arange(0, BK)
        w2_tile = tl.load(w2_ptr + offs_k[:, None] * N1 + offs_n[None, :])
        out_tile = tl.dot(h, w2_tile)
        b2 = tl.load(b2_ptr + offs_k)
        out_tile = out_tile + b2[None, :]
        out_tile = tl.minimum(tl.maximum(out_tile, clamp_min), clamp_max)
        tl.store(out_ptr + offs_m[:, None] * N2 + offs_k[None, :],
                 out_tile, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.module_dict = nn.ModuleDict(module_dict)

    def forward(self, x):
        linear1 = self.module_dict["linear1"]
        linear2 = self.module_dict["linear2"]
        w1 = linear1.weight
        b1 = linear1.bias
        w2 = linear2.weight
        b2 = linear2.bias

        M = x.shape[0]
        N1 = w1.shape[0]
        N2 = w2.shape[0]

        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BM = 32
        BN = 32
        BK = 32
        grid = ((M // BM) * (N1 // BN),)

        _fused_kernel[grid](
            x, w1, b1, w2, b2, out,
            M, N1, N2,
            self.clamp_min, self.clamp_max,
            BM=BM, BN=BN, BK=BK,
        )
        return out
