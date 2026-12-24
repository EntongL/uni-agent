import torch
import triton
import triton.language as tl


@triton.jit
def _clip_mean_dim1(Xp, Op, M, N, clip_value, BLOCK_N: tl.constexpr):
    # reduce over dim 1 (N), output shape (M,)
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    base = Xp + row * N + offs_n
    acc = tl.zeros((BLOCK_N,), dtype=Xp.dtype.element_ty)
    cnt = 0
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        msk = offs < N
        ptrs = Xp + row * N + offs
        v = tl.load(ptrs, mask=msk, other=0.0)
        v = tl.minimum(tl.maximum(v, 0.0), clip_value)
        acc += tl.where(msk, v, 0.0)
        cnt += tl.sum(tl.where(msk, 1.0, 0.0))
    out = acc / cnt
    tl.store(Op + row, out)


@triton.jit
def _clip_mean_dim1_blocked(Xp, Op, M, N, clip_value, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # 2D tile reduce over dim 1
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    acc = tl.zeros((BLOCK_M,), dtype=Xp.dtype.element_ty)
    cnt = 0.0
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        msk_n = offs < N
        ptrs = Xp + offs_m[:, None] * N + offs[None, :]
        m2d = mask_m[:, None] & msk_n[None, :]
        v = tl.load(ptrs, mask=m2d, other=0.0)
        v = tl.minimum(tl.maximum(v, 0.0), clip_value)
        acc += tl.sum(tl.where(msk_n[None, :], v, 0.0), axis=1)
        cnt += tl.sum(tl.where(msk_n, 1.0, 0.0).to(Xp.dtype.element_ty))
    out = acc / cnt
    tl.store(Op + offs_m, out, mask=mask_m)


@triton.jit
def _clip_mean_dim0_blocked(Xp, Op, M, N, clip_value, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # reduce over dim 0 (M), output shape (N,)
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=Xp.dtype.element_ty)
    cnt = 0.0
    for start in range(0, M, BLOCK_M):
        offs = start + tl.arange(0, BLOCK_M)
        msk_m = offs < M
        ptrs = Xp + offs[:, None] * N + offs_n[None, :]
        m2d = msk_m[:, None] & mask_n[None, :]
        v = tl.load(ptrs, mask=m2d, other=0.0)
        v = tl.minimum(tl.maximum(v, 0.0), clip_value)
        acc += tl.sum(tl.where(msk_m[:, None], v, 0.0), axis=0)
        cnt += tl.sum(tl.where(msk_m, 1.0, 0.0).to(Xp.dtype.element_ty))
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
            BLOCK_N = triton.next_power_of_2(N)
            if BLOCK_N <= 2048 and M <= 65535:
                _clip_mean_dim1[(M,)](x, o, M, N, clip_value, BLOCK_N=BLOCK_N)
            else:
                BLOCK_M = 32
                grid = (triton.cdiv(M, BLOCK_M),)
                _clip_mean_dim1_blocked[grid](x, o, M, N, clip_value, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        else:
            o = torch.empty((N,), device=x.device, dtype=x.dtype)
            BLOCK_N = 32
            BLOCK_M = triton.next_power_of_2(M)
            grid = (triton.cdiv(N, BLOCK_N),)
            _clip_mean_dim0_blocked[grid](x, o, M, N, clip_value, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return o
