import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def mm_transposed_kernel(
    a_ptr, w_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """out (M, N) = A (M, K) @ W^T, W (N, K); full-K single-tile tl.dot."""
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K
    a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :], other=0.0)      # (BM, BK)
    w = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :], other=0.0)      # (BN, BK)
    acc = tl.dot(a, tl.trans(w))                                        # (BM, BN) f32
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples
        self.input_features = input_features
        self.output_features = output_features

    def forward(self, input_tensor):
        A = input_tensor.contiguous()
        W = self.weight.contiguous()
        M, K = A.shape
        N = W.shape[0]
        out = torch.empty_like(A, shape=(M, N))
        if out.numel() == 0:
            return out
        BM = max(16, triton.next_power_of_2(M))
        BN = max(16, triton.next_power_of_2(N))
        BK = max(16, triton.next_power_of_2(K))
        mm_transposed_kernel[(1, 1)](A, W, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
