import torch
import triton
import triton.language as tl


@triton.jit
def _cosine_self_index_select_kernel(
    X, IDX, OUT,
    R, C, K,
    eps,
    DIM: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    # x is a contiguous 2D tensor of shape (R, C).
    # torch.index_select(x, DIM, index) then F.cosine_similarity(t, t, dim=-1).
    #
    # DIM == 1 : indexed shape (R, K); out[i] reduces f in [0,K): v = x[i, index[f]]
    # DIM == 0 : indexed shape (K, C); out[j] reduces c in [0,C): v = x[index[j], c]
    pid = tl.program_id(0)

    if DIM == 1:
        offs_f = tl.arange(0, BLOCK_F)
        fmask = offs_f < K
        idx_vec = tl.load(IDX + offs_f, mask=fmask, other=0)
        for rr in tl.static_range(ROWS_PER_PROG):
            row = pid * ROWS_PER_PROG + rr
            rmask = row < R
            base = X + row * C
            v = tl.load(base + idx_vec, mask=fmask & rmask, other=0.0)
            v = tl.where(fmask, v, 0.0)
            vv = v * v
            ss = tl.sum(vv)
            norm = tl.sqrt(ss)
            cos = ss / (norm * norm + eps)
            tl.store(OUT + row, cos, mask=rmask)
    else:
        offs_c = tl.arange(0, BLOCK_F)
        cmask = offs_c < C
        for rr in tl.static_range(ROWS_PER_PROG):
            j = pid * ROWS_PER_PROG + rr
            jmask = j < K
            src_row = tl.load(IDX + j, mask=jmask, other=0)
            base = X + src_row * C
            v = tl.load(base + offs_c, mask=cmask & jmask, other=0.0)
            v = tl.where(cmask, v, 0.0)
            vv = v * v
            ss = tl.sum(vv)
            norm = tl.sqrt(ss)
            cos = ss / (norm * norm + eps)
            tl.store(OUT + j, cos, mask=jmask)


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
        dim = int(self.dim)
        eps = self.eps

        R = x.shape[0]
        C = x.shape[1]
        K = idx.numel()

        if dim == 1:
            n_out = R
            f_len = K
        else:
            n_out = K
            f_len = C

        out = torch.empty((n_out,), device=dev, dtype=x.dtype)
        if n_out == 0:
            return out

        BLOCK_F = triton.next_power_of_2(f_len)
        ROWS_PER_PROG = 1
        nprog = triton.cdiv(n_out, ROWS_PER_PROG)
        _cosine_self_index_select_kernel[(nprog,)](
            x, idx, out, R, C, K, eps,
            DIM=dim, ROWS_PER_PROG=ROWS_PER_PROG, BLOCK_F=BLOCK_F,
        )
        return out
