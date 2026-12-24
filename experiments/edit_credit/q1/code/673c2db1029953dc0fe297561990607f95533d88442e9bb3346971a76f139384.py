import torch
import triton
import triton.language as tl


@triton.jit
def _self_cosine_kernel(X, SEL, OUT, M, N, L, R, eps, IS_DIM1: tl.constexpr, BLOCK_R: tl.constexpr):
    # X is (M, N) row-major contiguous. SEL is the index tensor.
    # Produces out[p] = cosine_similarity(v_p, v_p) over R gathered values v_p.
    #   IS_DIM1: out length L=M, v_p[r] = X[p, SEL[r]]          (gather cols of row p)
    #   else:    out length L=K, v_p[r] = X[SEL[p], r]          (full row SEL[p])
    # Mirrors F.cosine_similarity(t, t, dim=reduce): n = clamp(||t||, eps); t = t / n; out = sum(t * t)
    p = tl.program_id(0)
    offs = tl.arange(0, BLOCK_R)
    mask = offs < R
    if IS_DIM1:
        sel = tl.load(SEL + offs, mask=mask, other=0)
        vals = tl.load(X + p * N + sel, mask=mask, other=0.0)
    else:
        row = tl.load(SEL + p)
        vals = tl.load(X + row * N + offs, mask=mask, other=0.0)
    sq = vals * vals
    num = tl.sum(tl.where(mask, sq, 0.0))
    norm = tl.sqrt(num)
    inv = 1.0 / tl.maximum(norm, eps)
    x1 = vals * inv
    out = tl.sum(tl.where(mask, x1 * x1, 0.0))
    tl.store(OUT + p, out)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, index):
        super().__init__()
        self.index = torch.nn.Parameter(index, requires_grad=False)
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        sel = self.index.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        eps = 1e-8
        dev = x.device
        if self.dim == 1:
            L = M
            R = sel.shape[0]
            out = torch.empty((L,), device=dev, dtype=x.dtype)
            BLOCK_R = triton.next_power_of_2(R)
            _self_cosine_kernel[(L,)](x, sel, out, M, N, L, R, eps, IS_DIM1=True, BLOCK_R=BLOCK_R)
        else:
            L = sel.shape[0]
            R = N
            out = torch.empty((L,), device=dev, dtype=x.dtype)
            BLOCK_R = triton.next_power_of_2(R)
            _self_cosine_kernel[(L,)](x, sel, out, M, N, L, R, eps, IS_DIM1=False, BLOCK_R=BLOCK_R)
        return out
