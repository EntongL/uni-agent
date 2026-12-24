import torch
import triton
import triton.language as tl


@triton.jit
def _clip_mean_dim1_row(Xp, Op, N, clip_value, BLOCK_N: tl.constexpr):
    # one program per row, reduce whole row (N fits in BLOCK_N) over dim 1
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    msk_n = offs_n < N
    ptrs = Xp + row * N + offs_n
    v = tl.load(ptrs, mask=msk_n, other=0.0)
    v = tl.minimum(tl.maximum(v, 0.0), clip_value)
    s = tl.sum(tl.where(msk_n, v, 0.0))
    ncnt = tl.sum(tl.where(msk_n, 1.0, 0.0).to(v.dtype))
    out = s / ncnt
    tl.store(Op + row, out)


@triton.jit
def _clip_mean_dim1_blocked(Xp, Op, M, N, clip_value, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # 2D tile reduce over dim 1, loops when N > BLOCK_N
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    acc = tl.zeros((BLOCK_M,), dtype=Xp.dtype.element_ty)
    cnt = tl.zeros((BLOCK_M,), dtype=Xp.dtype.element_ty)
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        msk_n = offs < N
        ptrs = Xp + offs_m[:, None] * N + offs[None, :]
        m2d = mask_m[:, None] & msk_n[None, :]
        v = tl.load(ptrs, mask=m2d, other=0.0)
        v = tl.minimum(tl.maximum(v, 0.0), clip_value)
        acc += tl.sum(tl.where(msk_n[None, :], v, 0.0), axis=1)
        cols = tl.sum(tl.where(msk_n, 1.0, 0.0).to(Xp.dtype.element_ty))
        cnt += tl.full((BLOCK_M,), cols, dtype=Xp.dtype.element_ty)
    out = acc / cnt
    tl.store(Op + offs_m, out, mask=mask_m)


@triton.jit
def _clip_mean_dim0_blocked(Xp, Op, M, N, clip_value, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # reduce over dim 0 (M), output shape (N,)
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=Xp.dtype.element_ty)
    cnt = tl.zeros((BLOCK_N,), dtype=Xp.dtype.element_ty)
    for start in range(0, M, BLOCK_M):
        offs = start + tl.arange(0, BLOCK_M)
        msk_m = offs < M
        ptrs = Xp + offs[:, None] * N + offs_n[None, :]
        m2d = msk_m[:, None] & mask_n[None, :]
        v = tl.load(ptrs, mask=m2d, other=0.0)
        v = tl.minimum(tl.maximum(v, 0.0), clip_value)
        acc += tl.sum(tl.where(msk_m[:, None], v, 0.0), axis=0)
        rowc = tl.sum(tl.where(msk_m, 1.0, 0.0).to(Xp.dtype.element_ty))
        cnt += tl.full((BLOCK_N,), rowc, dtype=Xp.dtype.element_ty)
    out = acc / cnt
    tl.store(Op + offs_n, out, mask=mask_n)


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
        if self.mean_value == 1:
            o = torch.empty((M,), device=x.device, dtype=x.dtype)
            BN = triton.next_power_of_2(N)
            if BN <= 1024:
                _clip_mean_dim1_row[(M,)](x, o, N, clip_value, BLOCK_N=BN)
            else:
                BM = 32
                BNb = min(triton.next_power_of_2(N), 1024)
                grid = (triton.cdiv(M, BM),)
                _clip_mean_dim1_blocked[grid](x, o, M, N, clip_value, BLOCK_M=BM, BLOCK_N=BNb)
        else:
            o = torch.empty((N,), device=x.device, dtype=x.dtype)
            BN = 32
            BM = min(triton.next_power_of_2(M), 1024)
            grid = (triton.cdiv(N, BN),)
            _clip_mean_dim0_blocked[grid](x, o, M, N, clip_value, BLOCK_M=BM, BLOCK_N=BN)
        return o
