import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_kernel(
    bias_ptr, mat1_ptr, mat2_ptr, out_ptr,
    B, M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    mat1_base = mat1_ptr + b * M * K
    mat2_base = mat2_ptr + b * K * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_offs = k0 + offs_k
        a = tl.load(mat1_base + (offs_m[:, None] * K) + k_offs[None, :],
                    mask=m_mask[:, None], other=0.0)
        c = tl.load(mat2_base + (k_offs[:, None] * N) + offs_n[None, :],
                    mask=n_mask[None, :], other=0.0)
        acc += tl.dot(a, c)

    bias_base = bias_ptr + b * M * N
    bias = tl.load(bias_base + (offs_m[:, None] * N) + offs_n[None, :],
                   mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    result = bias + acc

    out_base = out_ptr + b * M * N
    tl.store(out_base + (offs_m[:, None] * N) + offs_n[None, :], result,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, pad_value, batch_size, mat1_features, mat2_features, mat3_features):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.pad_value = pad_value
        self.batch_size = batch_size
        self.mat1_features = mat1_features
        self.mat2_features = mat2_features
        self.mat3_features = mat3_features
        self.bias = nn.Parameter(torch.randn(batch_size, mat1_features, mat3_features))

    def forward(self, x, mat1, mat2):
        out = torch.empty_like(self.bias)
        B, M, K, N = self.batch_size, self.mat1_features, self.mat2_features, self.mat3_features
        BM, BN, BK = 32, 32, 64
        grid = (M // BM, N // BN, B)
        _baddbmm_kernel[grid](
            self.bias, mat1, mat2, out,
            B, M, K, N,
            BM=BM, BN=BN, BK=BK,
        )
        return out
