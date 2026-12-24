import torch
import triton
import triton.language as tl


@triton.jit
def _diag_partial_kernel(X, PART_SUM, PART_CNT, N, K, BLOCK_SIZE: tl.constexpr):
    # One program per diagonal tile. Program pid owns diagonal indices
    # [pid*BLOCK_SIZE, (pid+1)*BLOCK_SIZE). Row-major (M,N): elem (i,i) at i*N+i.
    pid = tl.program_id(0)
    i0 = pid * BLOCK_SIZE
    idx = i0 + tl.arange(0, BLOCK_SIZE)
    mask = idx < K
    lin = idx * N + idx
    vals = tl.load(X + lin, mask=mask, other=0.0)
    tl.store(PART_SUM + pid, tl.sum(vals))
    tl.store(PART_CNT + pid, tl.sum(tl.where(mask, 1.0, 0.0)))


@triton.jit
def _diag_reduce_kernel(PART_SUM, PART_CNT, OUT, NT, RCHUNK: tl.constexpr):
    # Single program reduces the per-tile partials into mean = sum(sum)/sum(cnt).
    offs = tl.arange(0, RCHUNK)
    msk = offs < NT
    s = tl.sum(tl.load(PART_SUM + offs, mask=msk, other=0.0))
    c = tl.sum(tl.load(PART_CNT + offs, mask=msk, other=0.0))
    tl.store(OUT, s / c)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        xc = x.contiguous()
        M = xc.shape[0]
        N = xc.shape[1]
        K = M if M < N else N
        dt = xc.dtype
        dev = xc.device

        if K <= 0:
            # Empty diagonal: reference mean is nan; mirror torch semantics.
            return torch.mean(torch.diag(xc))

        BLOCK_SIZE = 32
        NT = (K + BLOCK_SIZE - 1) // BLOCK_SIZE

        f32 = torch.float32
        part_sum = torch.empty((NT,), device=dev, dtype=f32)
        part_cnt = torch.empty((NT,), device=dev, dtype=f32)
        out = torch.empty((), device=dev, dtype=f32)

        _diag_partial_kernel[(NT,)](xc, part_sum, part_cnt, N, K, BLOCK_SIZE=BLOCK_SIZE)

        # RCHUNK must be a power-of-two >= NT for the arange mask reduce.
        RCHUNK = 1
        while RCHUNK < NT:
            RCHUNK *= 2
        _diag_reduce_kernel[(1,)](part_sum, part_cnt, out, NT, RCHUNK=RCHUNK)

        return out.to(dt)


def get_inputs():
    return [torch.randn(1, 5)]


def get_init_inputs():
    return [1]
