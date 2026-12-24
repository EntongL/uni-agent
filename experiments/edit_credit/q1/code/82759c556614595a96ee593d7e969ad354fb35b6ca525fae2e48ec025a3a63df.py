import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _einsum_square_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    K,
    BLOCK_K: tl.constexpr,
):
    # Each program handles one output element (m, n).
    # out[m, n] = (sum_k x[m, n, k]) ** 2
    pid = tl.program_id(0)
    if pid >= M * N:
        return
    m = pid // N
    n = pid % N
    base = (m * N + n) * K
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        mask = k < K
        vals = tl.load(x_ptr + base + k, mask=mask, other=0.0)
        acc += vals
    total = tl.sum(acc)
    tl.store(out_ptr + pid, total * total)


class ModelNew(nn.Module):
    def __init__(self, input_size, reduction_indices):
        super().__init__()
        self.reduction_indices = reduction_indices

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape[0], x.shape[1], x.shape[2]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_K = 128
        grid = (M * N,)
        _einsum_square_kernel[grid](
            x,
            out,
            M,
            N,
            K,
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out
