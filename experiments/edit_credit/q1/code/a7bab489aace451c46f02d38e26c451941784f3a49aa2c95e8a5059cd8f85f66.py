import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(
    X, OUT,
    C, N, K, KPB,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # pid0 -> (k_tile, b) ; pid1 -> n
    pid0 = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = pid0 // KPB
    kt = pid0 % KPB

    offs_c = tl.arange(0, BLOCK_C)
    offs_k = tl.arange(0, BLOCK_K)
    kk = kt * BLOCK_K + offs_k

    # x[b, c, n, k]  ->  ptr = X + b*C*N*K + c*N*K + n*K + k
    ptrs = (X
            + b * C * N * K
            + offs_c[:, None] * (N * K)
            + pid_n * K
            + kk[None, :])
    mask = (offs_k[None, :] < K)

    m = tl.full((BLOCK_K,), float("-inf"), tl.float32)
    for c0 in range(0, C, BLOCK_C):
        tile = tl.load(ptrs + c0 * (N * K), mask=mask, other=float("-inf"))
        m = tl.maximum(m, tl.max(tile, 0))

    res = tl.log2(m)
    out_ptr = OUT + b * N * K + pid_n * K + kk
    tl.store(out_ptr, res, mask=offs_k < K)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, N, K = x.shape
        out = torch.empty((B, 1, N, K), dtype=x.dtype, device=x.device)

        BLOCK_C = min(32, triton.next_power_of_2(C))
        BLOCK_K = min(32, triton.next_power_of_2(K))
        KPB = triton.cdiv(K, BLOCK_K)

        grid = (KPB * B, N)
        _max_log2_kernel[grid](x, out, C, N, K, KPB, BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K)
        return out
