import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(x, w1, b1, y, batch, in_features, out_features,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = out_features // BN
    pid_m = pid // num_n
    pid_n = pid % num_n
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < batch
    n_mask = offs_n < out_features
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(in_features, BK)):
        offs_k = k * BK + tl.arange(0, BK)
        k_mask = offs_k < in_features
        a = tl.load(x + offs_m[:, None] * in_features + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w1 + offs_n[None, :] * in_features + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(a, b)
    bias = tl.load(b1 + offs_n, mask=n_mask, other=0.0)
    acc = tl.maximum(acc + bias[None, :], 0.0)
    tl.store(y + offs_m[:, None] * out_features + offs_n[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _linear_clamp_kernel(y, w2, b2, out, batch, in_features, out_features,
                         clamp_min, clamp_max,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = in_features // BN
    pid_m = pid // num_n
    pid_n = pid % num_n
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < batch
    n_mask = offs_n < in_features
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(out_features, BK)):
        offs_k = k * BK + tl.arange(0, BK)
        k_mask = offs_k < out_features
        a = tl.load(y + offs_m[:, None] * out_features + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w2 + offs_n[None, :] * out_features + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(a, b)
    bias = tl.load(b2 + offs_n, mask=n_mask, other=0.0)
    acc = tl.minimum(tl.maximum(acc + bias[None, :], clamp_min), clamp_max)
    tl.store(out + offs_m[:, None] * in_features + offs_n[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.module_dict = nn.ModuleDict(module_dict)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        w1 = self.module_dict["linear1"].weight
        b1 = self.module_dict["linear1"].bias
        w2 = self.module_dict["linear2"].weight
        b2 = self.module_dict["linear2"].bias
        batch = x.shape[0]
        in_features = x.shape[1]
        out_features = w1.shape[0]
        y = torch.empty((batch, out_features), device=x.device, dtype=torch.float32)
        out = torch.empty((batch, in_features), device=x.device, dtype=torch.float32)
        BM, BN, BK = 32, 32, 32
        _linear_relu_kernel[((batch // BM) * (out_features // BN),)](
            x, w1, b1, y, batch, in_features, out_features,
            BM=BM, BN=BN, BK=BK)
        _linear_clamp_kernel[((batch // BM) * (in_features // BN),)](
            y, w2, b2, out, batch, in_features, out_features,
            self.clamp_min, self.clamp_max,
            BM=BM, BN=BN, BK=BK)
        return out
