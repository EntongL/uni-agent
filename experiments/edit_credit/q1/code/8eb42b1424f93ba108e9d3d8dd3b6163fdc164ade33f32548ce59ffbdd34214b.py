import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(
    X, OUT,
    C, N, K,
    BLOCK_C: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_nk = tl.program_id(0)
    pid_b = tl.program_id(1)

    # split flattened (n, k) index into n and k
    n = pid_nk // K
    k = pid_nk % K

    offs_c = tl.arange(0, BLOCK_C)
    offs_n = tl.arange(0, BLOCK_N)

    # base pointer for this (b, c=0, n=0, k) element
    base = X + pid_b * C * N * K + k
    m = tl.full((), float("-inf"), tl.float32)

    for c0 in range(0, C, BLOCK_C):
        cc = c0 + offs_c
        # gather tile (BLOCK_C, BLOCK_N) -> x[b, c, n0+offs_n, k]
        ptrs = base + cc[:, None] * (N * K) + offs_n[None, :]
        tile = tl.load(ptrs, mask=offs_n[None, :] < N, other=float("-inf"))
        m = tl.maximum(m, tl.max(tile, 1))

    res = tl.log2(m)
    out_ptr = OUT + pid_b * N * K + n * K + k
    tl.store(out_ptr, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, N, K = x.shape
        out = torch.empty((B, 1, N, K), dtype=x.dtype, device=x.device)

        BLOCK_C = min(128, triton.next_power_of_2(C))
        BLOCK_N = min(64, triton.next_power_of_2(N))

        grid = (N * K, B)
        _max_log2_kernel[grid](x, out, C, N, K, BLOCK_C=BLOCK_C, BLOCK_N=BLOCK_N)
        return out
