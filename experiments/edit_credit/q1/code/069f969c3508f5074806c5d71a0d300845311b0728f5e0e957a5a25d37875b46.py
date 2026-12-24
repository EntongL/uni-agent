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
    # one program handles one (b, n); reduce max over ALL channel c -> (BLOCK_K) -> log2
    n = tl.program_id(0)
    b = tl.program_id(1)

    offs_c = tl.arange(0, BLOCK_C)
    offs_k = tl.arange(0, BLOCK_K)

    # x[b, c, n, k]
    base = X + b * C * N * K + n * K
    ptrs = base + offs_c[:, None] * (N * K) + offs_k[None, :]

    m = tl.full((BLOCK_K,), float("-inf"), tl.float32)
    for c0 in range(0, C, BLOCK_C):
        tile = tl.load(ptrs + c0 * (N * K))
        m = tl.maximum(m, tl.max(tile, 0))

    res = tl.log2(m)
    tl.store(OUT + b * N * K + n * K + offs_k, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, N, K = x.shape
        out = torch.empty((B, 1, N, K), dtype=x.dtype, device=x.device)

        BLOCK_C = min(128, triton.next_power_of_2(C))
        BLOCK_K = min(128, triton.next_power_of_2(K))

        grid = (N, B)
        _max_log2_kernel[grid](x, out, C, N, K,
                               BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K)
        return out
