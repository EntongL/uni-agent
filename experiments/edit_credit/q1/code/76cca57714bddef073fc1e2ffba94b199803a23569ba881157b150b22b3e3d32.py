import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(
    X, OUT,
    C, N, K,
    BLOCK_C: tl.constexpr,
):
    # one program per (n, k, b); reduce max over channel c, then log2
    pid_nk = tl.program_id(0)
    b = tl.program_id(1)

    n = pid_nk // K
    k = pid_nk % K

    offs_c = tl.arange(0, BLOCK_C)
    # x[b, c, n, k]
    base = X + b * C * N * K + n * K + k
    ptrs = base + offs_c * (N * K)

    m = tl.full((), float("-inf"), tl.float32)
    for c0 in range(0, C, BLOCK_C):
        tile = tl.load(ptrs + c0 * (N * K))
        m = tl.maximum(m, tl.max(tile))

    res = tl.log2(m)
    tl.store(OUT + b * N * K + n * K + k, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, N, K = x.shape
        out = torch.empty((B, 1, N, K), dtype=x.dtype, device=x.device)

        BLOCK_C = min(64, triton.next_power_of_2(C))

        grid = (N * K, B)
        _max_log2_kernel[grid](x, out, C, N, K, BLOCK_C=BLOCK_C)
        return out
