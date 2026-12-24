import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_flat_kernel(
    X, OUT,
    N, C, M, K,
    MK,          # M * K
    MKP,         # cdiv(MK, BLOCK_E) * BLOCK_E
    BLOCK_E: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // MKP
    r = pid % MKP

    s_n = C * MK
    s_c = MK
    s_m = K

    base = r * BLOCK_E
    offs = tl.arange(0, BLOCK_E)

    m = base // K
    k = base % K
    m = tl.where(m < M, m, M - 1)
    k = tl.where(k < K, k, K - 1)
    mk_off = m * s_m + k

    running_max = tl.full((BLOCK_E,), float("-inf"), dtype=tl.float32)
    base_ptr = n * s_n + mk_off  # (BLOCK_E,)

    for c in tl.range(0, C, BLOCK_C):
        cc = c + tl.arange(0, BLOCK_C)
        ptrs = base_ptr[None, :] + cc[:, None] * s_c
        x = tl.load(X + ptrs)  # (BLOCK_C, BLOCK_E)
        running_max = tl.maximum(running_max, tl.max(x, axis=0))

    result = tl.math.log2(running_max)
    tl.store(OUT + base, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, M, K = x.shape

        MK = M * K
        BLOCK_E = 4096
        BLOCK_C = 2
        MKP = triton.cdiv(MK, BLOCK_E) * BLOCK_E
        grid = (N * MKP,)

        out = torch.empty((N, 1, M, K), dtype=x.dtype, device=x.device)

        _max_log2_flat_kernel[grid](
            x, out,
            N, C, M, K,
            MK, MKP,
            BLOCK_E=BLOCK_E,
            BLOCK_C=BLOCK_C,
        )
        return out
