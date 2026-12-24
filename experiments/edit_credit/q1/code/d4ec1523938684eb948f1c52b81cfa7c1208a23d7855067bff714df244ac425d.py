import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pabs_pow(axm, p_exp):
    # |x|^p computed without tl.pow; safe at 0.
    # p==2 fast exact path; general path via exp(p*log) guarded at zero.
    is_two = (p_exp == 2.0)
    two_res = axm * axm
    lg = tl.log(tl.maximum(axm, 1e-38))
    gen_res = tl.exp(p_exp * lg)
    gen_res = tl.where(axm > 0.0, gen_res, 0.0)
    return tl.where(is_two, two_res, gen_res)


@triton.jit
def _root(sump, p_exp):
    # sump^(1/p) without tl.pow; safe at 0.
    is_two = (p_exp == 2.0)
    two_res = tl.sqrt(sump)
    lg = tl.log(tl.maximum(sump, 1e-38))
    gen_res = tl.exp(lg / p_exp)
    gen_res = tl.where(sump > 0.0, gen_res, 0.0)
    return tl.where(is_two, two_res, gen_res)


@triton.jit
def _triu_normalize_2d_kernel(
    Xp, Op,
    M, N,
    diagonal, p_exp, eps,
    reduce_dim0,  # 1 if normalize reduces over dim 0 (rows), 0 if over dim 1 (cols)
    BM: tl.constexpr, BN: tl.constexpr,
):
    # Single program covers the whole (small) 2D tensor via masks.
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    x_ptrs = Xp + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=mask2d, other=0.0)

    # triu mask: keep element (i, j) if j - i >= diagonal
    i_idx = offs_m[:, None].to(tl.int32)
    j_idx = offs_n[None, :].to(tl.int32)
    triu_keep = (j_idx - i_idx) >= diagonal
    xm = tl.where(triu_keep & mask2d, x, 0.0)

    # p-norm: ||x||_p = (sum |x|^p)^(1/p); denom = max(norm, eps); out = xm / denom
    axm = tl.abs(xm)
    ppow = _pabs_pow(axm, p_exp)

    if reduce_dim0:
        # reduce over rows (dim 0): for each column j, sum over i -> shape [BN]
        sump = tl.sum(ppow, axis=0)
        norm = _root(sump, p_exp)
        denom = tl.maximum(norm, eps)  # [BN]
        out = xm / denom[None, :]
    else:
        # reduce over cols (dim 1): for each row i, sum over j -> shape [BM]
        sump = tl.sum(ppow, axis=1)
        norm = _root(sump, p_exp)
        denom = tl.maximum(norm, eps)  # [BM]
        out = xm / denom[:, None]

    o_ptrs = Op + offs_m[:, None] * N + offs_n[None, :]
    tl.store(o_ptrs, out, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, p, dim, eps):
        super().__init__()
        self.input_size = input_size
        self.p = p
        self.dim = dim
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        nd = x.dim()
        M = x.shape[0]
        N = x.shape[1] if nd > 1 else x.shape[0]
        out = torch.empty_like(x)

        p_val = float(self.p)
        BM = triton.next_power_of_2(max(1, M))
        BN = triton.next_power_of_2(max(1, N))
        reduce_dim0 = (int(self.dim) % max(1, nd)) == 0

        _triu_normalize_2d_kernel[(1,)](
            x, out,
            M, N,
            self.input_size, p_val, self.eps,
            reduce_dim0,
            BM=BM, BN=BN,
        )
        return out
