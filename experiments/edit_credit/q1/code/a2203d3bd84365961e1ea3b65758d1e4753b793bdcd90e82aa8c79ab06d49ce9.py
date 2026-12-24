import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(
    X, OUT,
    C, N, K,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # one program handles one (b, n) and a BLOCK_K tile of k
    pid_k = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_c = tl.arange(0, BLOCK_C)
    offs_k = tl.arange(0, BLOCK_K)
    kk = pid_k * BLOCK_K + offs_k

    # x[b, c, n, k]  ->  ptr = X + b*C*N*K + c*N*K + n*K + k
    ptrs = (X
            + pid_b * C * N * K
            + offs_c[:, None] * (N * K)
            + pid_n * K
            + kk[None, :])
    mask = (offs_k[None, :] < K)

    m = tl.full((BLOCK_K,), float("-inf"), tl.float32)
    for c0 in range(0, C, BLOCK_C):
        cc = c0 + offs_c
        tile = tl.load(ptrs + c0 * (N * K), mask=mask, other=float("-inf"))
        m = tl.maximum(m, tl.max(tile, 0))

    res = tl.log2(m)
    out_ptr = OUT + pid_b * N * K + pid_n * K + kk
    tl.store(out_ptr, res, mask=offs_k < K)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, N, K = x.shape
        out = torch.empty((B, 1, N, K), dtype=x.dtype, device=x.device)

        BLOCK_C = min(128, triton.next_power_of_2(C))
        BLOCK_K = min(128, triton.next_power_of_2(K))

        grid = (triton.cdiv(K, BLOCK_K), N, B)
        _max_log2_kernel[grid](x, out, C, N, K, BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K)
        return out
