import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_count_kernel(
    X, P,
    M, N,
    SOFTMAX_DIM: tl.constexpr,
    CNT_DIM: tl.constexpr,
    ROWS: tl.constexpr,
    N_TILE: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    r0 = pid_r * ROWS
    offs_r = r0 + tl.arange(0, ROWS)
    offs_c = pid_c * N_TILE + tl.arange(0, N_TILE)
    x_ptrs = X + offs_r[:, None] * N + offs_c[None, :]
    x = tl.load(x_ptrs)

    if SOFTMAX_DIM == 0:
        # reduce over M axis (axis 0): x[ROWS, N_TILE] -> per-column stats
        m = tl.max(x, axis=0)
        e = tl.exp(x - m[None, :])
        denom = tl.sum(e, axis=0)
        sm = e / denom[None, :]
        nz = (sm > 0).to(tl.int32)
        if CNT_DIM == 0:
            cnt = tl.sum(nz, axis=1).to(tl.int64)  # [ROWS]
            tl.store(P + offs_r[:, None] * N + offs_c[None, :], cnt[:, None])
        else:
            cnt = tl.sum(nz, axis=0).to(tl.int64)  # [N_TILE]
            tl.store(P + offs_r[:, None] * N + offs_c[None, :], cnt[None, :])
    else:
        # reduce over N axis (axis 1): x[ROWS, N_TILE] -> per-row stats
        m = tl.max(x, axis=1)
        e = tl.exp(x - m[:, None])
        denom = tl.sum(e, axis=1)
        sm = e / denom[:, None]
        nz = (sm > 0).to(tl.int32)
        if CNT_DIM == 0:
            cnt = tl.sum(nz, axis=0).to(tl.int64)  # [N_TILE]
            tl.store(P + offs_r[:, None] * N + offs_c[None, :], cnt[None, :])
        else:
            cnt = tl.sum(nz, axis=1).to(tl.int64)  # [ROWS]
            tl.store(P + offs_r[:, None] * N + offs_c[None, :], cnt[:, None])


@triton.jit
def _combine_kernel(
    P, OUT,
    M, N,
    R: tl.constexpr, C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rr_off = tl.arange(0, R)[:, None]
    cc_off = tl.arange(0, C)[None, :]
    vals = tl.zeros((R, C), dtype=tl.int64)
    for rr in range(M // R):
        for cc in range(N // C):
            idx = (rr * R + rr_off) * N + (cc * C + cc_off)
            v = tl.load(P + idx)
            vals += v
    out_idx = (pid_r * R + tl.arange(0, R))[:, None] * N + (pid_c * C + tl.arange(0, C))[None, :]
    tl.store(OUT + out_idx, vals)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        SD = self.input_size
        CD = self.output_size
        ROWS = min(32, M)
        N_TILE = min(64, N)
        Mt = M // ROWS
        Nt = N // N_TILE
        P = torch.empty(Mt * Nt * ROWS * N_TILE, device=x.device, dtype=torch.int64)
        _softmax_count_kernel[(Mt, Nt)](
            x, P, M, N, SOFTMAX_DIM=SD, CNT_DIM=CD, ROWS=ROWS, N_TILE=N_TILE)
        if Mt > 1:
            OUT = torch.empty((M, N), device=x.device, dtype=torch.int64)
            _combine_kernel[(Mt, Nt)](P, OUT, M, N, R=ROWS, C=N_TILE)
        else:
            OUT = P.reshape(M, N)
        if CD == 0:
            return OUT.sum(dim=1)
        return OUT.sum(dim=0)


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
