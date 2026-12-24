import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    # x shape: (M, N, K). Sum over K -> (M, N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K):
        plane = tl.load(x_ptr + offs_m[:, None] * N * K + offs_n[None, :] * K + k,
                        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N), other=0.0)
        acc += plane

    # Softmax over N (axis=1)
    row_max = tl.max(acc, axis=1)  # (BLOCK_M,)
    exp = tl.exp(acc - row_max[:, None])
    row_sum = tl.sum(exp, axis=1)  # (BLOCK_M,)
    softmax = exp / row_sum[:, None]

    # Tril: keep where n <= m (using actual row index)
    tril_mask = offs_n[None, :] <= offs_m[:, None]
    result = tl.where(tril_mask, softmax, 0.0)

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result,
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)
        BLOCK_M = 16
        BLOCK_N = 32
        grid = ((M + BLOCK_M - 1) // BLOCK_M,)
        _sum_softmax_tril_kernel[grid](
            x, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
