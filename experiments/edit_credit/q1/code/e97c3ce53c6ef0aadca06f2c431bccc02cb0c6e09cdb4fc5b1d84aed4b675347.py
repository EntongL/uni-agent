import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(
    X, OUT,
    C, N, K,
    BLOCK_C: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # one program handles one (b, n_tile, k_tile); tile = BLOCK_N x BLOCK_K outputs
    pid_nk = tl.program_id(0)
    b = tl.program_id(1)

    nk = BLOCK_N * BLOCK_K
    nt = pid_nk // nk
    kt = pid_nk % nk

    n0 = nt * BLOCK_N
    k0 = kt * BLOCK_K

    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_c = tl.arange(0, BLOCK_C)

    # 3D tile (BLOCK_C, BLOCK_N, BLOCK_K) over x[b, c, n0+n, k0+k]
    # stride: c -> N*K, n -> K, k -> 1
    ptrs = (X
            + b * C * N * K
            + offs_c[:, None, None] * (N * K)
            + (n0 + offs_n[None, :, None]) * K
            + (k0 + offs_k[None, None, :]))

    m = tl.full((BLOCK_N, BLOCK_K), float("-inf"), tl.float32)
    for c0 in range(0, C, BLOCK_C):
        tile = tl.load(ptrs + c0 * (N * K))
        m = tl.maximum(m, tl.max(tile, 0))

    res = tl.log2(m)

    out_ptr = (OUT
               + b * N * K
               + (n0 + offs_n[:, None]) * K
               + (k0 + offs_k[None, :]))
    tl.store(out_ptr, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, N, K = x.shape
        out = torch.empty((B, 1, N, K), dtype=x.dtype, device=x.device)

        BLOCK_C = min(16, triton.next_power_of_2(C))
        BLOCK_N = min(16, triton.next_power_of_2(N))
        BLOCK_K = min(128, triton.next_power_of_2(K))

        NT = triton.cdiv(N, BLOCK_N)
        KT = triton.cdiv(K, BLOCK_K)
        grid = (NT * KT, B)
        _max_log2_kernel[grid](x, out, C, N, K,
                               BLOCK_C=BLOCK_C, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
