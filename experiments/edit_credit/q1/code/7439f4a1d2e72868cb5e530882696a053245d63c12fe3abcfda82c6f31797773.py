import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(out_ptr, input1_ptr, input2_ptr, M, N, K,
                       BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    # input1, input2: (N, M, K); cumsum along axis 1 (size M)
    # out: (N, 2*M, K)
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    k0 = pid_k * BLOCK_K
    offs_k = k0 + tl.arange(0, BLOCK_K)
    offs_m = tl.arange(0, BLOCK_M)

    v1 = tl.load(input1_ptr + pid_n * M * K + offs_m[:, None] * K + offs_k[None, :])
    c1 = tl.cumsum(v1, 0)
    tl.store(out_ptr + pid_n * (2 * M) * K + offs_m[:, None] * K + offs_k[None, :], c1)

    v2 = tl.load(input2_ptr + pid_n * M * K + offs_m[:, None] * K + offs_k[None, :])
    c2 = tl.cumsum(v2, 0)
    tl.store(out_ptr + pid_n * (2 * M) * K + (M + offs_m)[:, None] * K + offs_k[None, :], c2)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, input1, input2):
        N, M, K = input1.shape
        out = torch.empty((N, 2 * M, K), dtype=input1.dtype, device=input1.device)
        BLOCK_K = 128
        grid = (N, K // BLOCK_K)
        _cumsum_cat_kernel[grid](out, input1, input2, M, N, K, BLOCK_M=M, BLOCK_K=BLOCK_K)
        return out
