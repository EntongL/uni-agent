import torch
import triton
import triton.language as tl


@triton.jit
def _clip_mean_reduce(Xp, Op, M, N, clip_value, REDUCE_DIM: tl.constexpr, BLOCK: tl.constexpr):
    # Single kernel. Each program computes one output element by reducing the
    # chosen dimension in BLOCK-sized tiles. REDUCE_DIM==1 reduces over N (cols),
    # output length M, row-major stride N. REDUCE_DIM==0 reduces over M (rows),
    # output length N, element (i,j) at i*N+j.
    oidx = tl.program_id(0)
    acc = tl.zeros((BLOCK,), dtype=Xp.dtype.element_ty)
    cnt = tl.zeros((BLOCK,), dtype=Xp.dtype.element_ty)
    if REDUCE_DIM == 1:
        # fixed row = oidx, sweep columns
        row_base = Xp + oidx * N
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            msk = offs < N
            v = tl.load(row_base + offs, mask=msk, other=0.0)
            v = tl.minimum(tl.maximum(v, 0.0), clip_value)
            acc += tl.where(msk, v, 0.0)
            cnt += tl.where(msk, 1.0, 0.0).to(Xp.dtype.element_ty)
    else:
        # fixed col = oidx, sweep rows
        for start in range(0, M, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            msk = offs < M
            v = tl.load(Xp + offs * N + oidx, mask=msk, other=0.0)
            v = tl.minimum(tl.maximum(v, 0.0), clip_value)
            acc += tl.where(msk, v, 0.0)
            cnt += tl.where(msk, 1.0, 0.0).to(Xp.dtype.element_ty)
    rsum = tl.sum(acc)
    rcnt = tl.sum(cnt)
    out = rsum / rcnt
    tl.store(Op + oidx, out)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_value, mean_value):
        super().__init__()
        self.clip_value = clip_value
        self.mean_value = mean_value

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        clip_value = float(self.clip_value)
        rv = int(self.mean_value)
        if rv == 1:
            out_len = M
            reduce_dim = 1
            red_len = N
        else:
            out_len = N
            reduce_dim = 0
            red_len = M
        o = torch.empty((out_len,), device=x.device, dtype=x.dtype)
        BLOCK = 128
        if red_len <= BLOCK:
            BLOCK = triton.next_power_of_2(red_len)
        _clip_mean_reduce[(out_len,)](x, o, M, N, clip_value, REDUCE_DIM=reduce_dim, BLOCK=BLOCK)
        return o
