import torch
import triton
import triton.language as tl


@triton.jit
def _cosine_self_dim1_kernel(
    X, IDX, OUT,
    R, C, K,
    eps,
    ROWS_PER_PROG: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    # Selecting along dim=1 of a 2D x (R, C).
    # indexed[i, f] = x[i, index[f]], shape (R, K)
    # out[i] = sum_f v^2 / (sqrt(sum_f v^2) * sqrt(sum_f v^2) + eps), v = indexed[i, :]
    pid = tl.program_id(0)
    row0 = pid * ROWS_PER_PROG

    offs_f = tl.arange(0, BLOCK_F)
    idx_vec = tl.load(IDX + offs_f, mask=offs_f < K, other=0)
    idx_mask = offs_f < K

    for r in tl.static_range(ROWS_PER_PROG):
        row = row0 + r
        rmask = row < R
        base = X + row * C
        # gather features: x[row, index[f]]
        v = tl.load(base + idx_vec, mask=idx_mask & rmask, other=0.0)
        v = tl.where(idx_mask, v, 0.0)
        vv = v * v
        ss = tl.sum(vv)
        norm = tl.sqrt(ss)
        denom = norm * norm + eps
        cos = ss / denom
        tl.store(OUT + row, cos, mask=rmask)


@triton.jit
def _cosine_self_dim0_kernel(
    X, IDX, OUT,
    R, C, K,
    eps,
    BLOCK_F: tl.constexpr,
):
    # Selecting along dim=0 of a 2D x (R, C).
    # indexed[j, c] = x[index[j], c], shape (K, C)
    # out[j] = sum_c v^2 / (sqrt(sum_c v^2)*sqrt(sum_c v^2) + eps), v = indexed[j, :]
    j = tl.program_id(0)
    jm = j < K
    src_row = tl.load(IDX + j, mask=jm, other=0)

    offs_c = tl.arange(0, BLOCK_F)
    cmask = offs_c < C
    base = X + src_row * C
    v = tl.load(base + offs_c, mask=cmask & jm, other=0.0)
    v = tl.where(cmask, v, 0.0)
    vv = v * v
    ss = tl.sum(vv)
    norm = tl.sqrt(ss)
    denom = norm * norm + eps
    cos = ss / denom
    tl.store(OUT + j, cos, mask=jm)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, index):
        super().__init__()
        self.dim = dim
        self.register_buffer("index", index)
        self.eps = 1e-8

    def forward(self, x):
        x = x.contiguous()
        idx = self.index.contiguous()
        dev = x.device
        dim = self.dim
        eps = self.eps

        if x.dim() == 1:
            # x is 1D (C,). index_select along dim 0 -> (K,). cosine over last dim (size 1).
            # Each scalar self-cosine = 1 (norm>0) ; replicate torch behaviour generally.
            K = idx.numel()
            out = torch.empty((K,), device=dev, dtype=x.dtype)
            if K == 0:
                return out
            _cosine_self_dim0_kernel[(triton.next_power_of_2(K),)](
                x, idx, out, x.numel(), 1, K, eps,
                BLOCK_F=triton.next_power_of_2(max(1, x.numel())),
            )
            return out

        R = x.shape[0]
        C = x.shape[1]
        K = idx.numel()

        if dim == 1:
            # indexed (R, K); output (R,)
            out = torch.empty((R,), device=dev, dtype=x.dtype)
            if R == 0:
                return out
            BLOCK_F = triton.next_power_of_2(max(1, K))
            ROWS_PER_PROG = 1
            nprog = triton.cdiv(R, ROWS_PER_PROG)
            _cosine_self_dim1_kernel[(nprog,)](
                x, idx, out, R, C, K, eps,
                ROWS_PER_PROG=ROWS_PER_PROG, BLOCK_F=BLOCK_F,
            )
            return out
        else:
            # dim == 0 : indexed (K, C); output (K,)
            out = torch.empty((K,), device=dev, dtype=x.dtype)
            if K == 0:
                return out
            BLOCK_F = triton.next_power_of_2(max(1, C))
            _cosine_self_dim0_kernel[(triton.next_power_of_2(K),)](
                x, idx, out, R, C, K, eps,
                BLOCK_F=BLOCK_F,
            )
            return out
