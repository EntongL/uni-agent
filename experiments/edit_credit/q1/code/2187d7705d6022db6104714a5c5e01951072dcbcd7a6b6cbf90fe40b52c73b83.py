import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_sort_kernel(
    x_ptr,
    y_ptr,
    M,            # original length along sort dim
    S,            # repeat_interleave repeats
    K,            # M * S
    BLOCK_R: tl.constexpr,   # pow2 >= M
    BLOCK_S: tl.constexpr,   # pow2 >= S
    BLOCK_K: tl.constexpr,   # pow2 >= K
):
    pid = tl.program_id(0)
    f = pid % M
    b = pid // M

    x_base = x_ptr + b * (M * K) + f * K
    y_base = y_ptr + b * (M * K) + f * K

    r = tl.arange(0, BLOCK_R)
    k = tl.arange(0, BLOCK_K)

    # x is 3D contiguous [B, F, M] after reshape: dim0 stride = M*K, dim1 stride = K,
    # dim2 (last) stride = 1.  So the 4 values x[b, f, :, k] live at x_base + r.
    x_row = tl.load(x_base + r)               # [BLOCK_R]

    # output position kk maps to source r = kk // S  (repeat_interleave along dim=1)
    kk = k[:, None]                           # [BLOCK_K, 1]
    r_idx = kk // S                           # [BLOCK_K, 1]

    out = tl.zeros((BLOCK_K,), dtype=x_row.dtype)
    for rj in tl.static_range(BLOCK_R):
        xrj = tl.sum(tl.where(r == rj, x_row, 0))
        contrib = tl.sum(
            tl.where(r_idx == rj,
                     tl.full((BLOCK_K, 1), xrj, dtype=x_row.dtype),
                     tl.zeros((BLOCK_K, 1), dtype=x_row.dtype)),
            axis=1)                            # [BLOCK_K]
        out += contrib

    # pad-sort: [K] -> [K, BLOCK_S] -> sort along axis1 (pow2) -> [K]
    out2d = tl.reshape(out, (BLOCK_K, BLOCK_S))
    out2d_sorted = tl.sort(out2d, dim=1)
    out_sorted = tl.reshape(out2d_sorted, (BLOCK_K,))
    tl.store(y_base + k, out_sorted)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super(ModelNew, self).__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        orig = x
        S = self.repeat_interleave_repeats
        x = x.reshape(orig.shape[0], orig.shape[1], -1)
        B, F, M = x.shape
        K = M * S
        y = torch.empty((B, F, K), device=x.device, dtype=x.dtype)

        BM = _next_pow2(M)
        BS = _next_pow2(S)
        BK = _next_pow2(K)
        grid = (B * F,)
        _repeat_interleave_sort_kernel[grid](
            x, y, M, S, K,
            BLOCK_R=BM, BLOCK_S=BS, BLOCK_K=BK,
        )
        return y.reshape(orig.shape[0], orig.shape[1], K, orig.shape[3])
