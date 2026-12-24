import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_count_row_kernel(
    X, P,
    M, N,
    SOFTMAX_DIM: tl.constexpr,
    CNT_DIM: tl.constexpr,
    ROWS: tl.constexpr,   # rows per program
    N_TILE: tl.constexpr, # columns per program
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    r0 = pid_r * ROWS
    offs_r = r0 + tl.arange(0, ROWS)
    offs_c = pid_c * N_TILE + tl.arange(0, N_TILE)

    # x[ROWS, N_TILE], element (i,j) = X[r0+i, pid_c*N_TILE+j]
    x_ptrs = X + offs_r[:, None] * N + offs_c[None, :]
    x = tl.load(x_ptrs)

    if SOFTMAX_DIM == 0:
        # reduce over the M axis: column j -> max over rows
        m = tl.max(x, axis=0)                 # [N_TILE]
        e = tl.exp(x - m[None, :])            # [ROWS, N_TILE]
        denom = tl.sum(e, axis=0)             # [N_TILE]
        sm = e / denom[None, :]
        nz = (sm > 0).to(tl.int32)
        if CNT_DIM == 0:
            cnt = tl.sum(nz, axis=1).to(tl.int64)  # per-row, [ROWS]
            tl.store(P + offs_r, cnt)
        else:
            cnt = tl.sum(nz, axis=0).to(tl.int64)  # [N_TILE]
            tl.store(P + offs_r * N + offs_c, cnt[None, :])
    else:
        # reduce over the N axis: row i -> max over cols
        m = tl.max(x, axis=1)                 # [ROWS]
        e = tl.exp(x - m[:, None])            # [ROWS, N_TILE]
        denom = tl.sum(e, axis=1)             # [ROWS]
        sm = e / denom[:, None]
        nz = (sm > 0).to(tl.int32)
        if CNT_DIM == 1:
            cnt = tl.sum(nz, axis=1).to(tl.int64)  # per-row, [ROWS]
            tl.store(P + offs_r, cnt)
        else:
            cnt = tl.sum(nz, axis=0).to(tl.int64)  # [N_TILE]
            tl.store(P + offs_r * N + offs_c, cnt[None, :])


@triton.jit
def _combine_kernel(
    P, OUT,
    M, N,
    R: tl.constexpr, C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_r = pid_r * R + tl.arange(0, R)
    offs_c = pid_c * C + tl.arange(0, C)
    vals = tl.zeros((R, C), dtype=tl.int64)
    for rr in range(M // R):
        for cc in range(N // C):
            v = tl.load(P + (rr * R + tl.arange(0, R)) * N + (cc * C + tl.arange(0, C)))
            vals += v
    tl.store(OUT + offs_r * N + offs_c, vals)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        SOFTMAX_DIM = self.input_size
        CNT_DIM = self.output_size
        CNT_AXIS = N if CNT_DIM == 1 else M

        # Kernel 1: full-row softmax + in-kernel count (no cross-tile softmax reduction).
        ROWS = min(32, M)
        N_TILE = N if SOFTMAX_DIM == 1 else min(64, N)
        P = torch.empty((M // ROWS, N // N_TILE, ROWS, N_TILE),
                        device=x.device, dtype=torch.int64)
        _softmax_count_row_kernel[(M // ROWS, N // N_TILE)](
            x, P, M, N, SOFTMAX_DIM=SOFTMAX_DIM, CNT_DIM=CNT_DIM,
            ROWS=ROWS, N_TILE=N_TILE,
        )

        if CNT_DIM == 0:
            # count axis = N; P = (Mt, Nt, R, N_TILE); partials over N (axis 1)
            Mt, Nt, R, NT = P.shape
            if Nt > 1:
                OUT = torch.empty((M, N), device=x.device, dtype=torch.int64)
                _combine_kernel[(M // R, N // NT)](P, OUT, M, N, R=R, C=NT)
            else:
                OUT = P.reshape(M, N)
            return OUT.sum(dim=1)  # collapse multi-tile axis 0 (M)
        else:
            # count axis = M; P = (Mt, Nt, R, NT); partials over M (axis 0)
            Mt, Nt, R, NT = P.shape
            if Mt > 1:
                OUT = torch.empty((M, N), device=x.device, dtype=torch.int64)
                _combine_kernel[(M // R, N // NT)](P, OUT, M, N, R=R, C=NT)
            else:
                OUT = P.reshape(M, N)
            return OUT.sum(dim=0)  # collapse multi-tile axis 1 (N)


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
