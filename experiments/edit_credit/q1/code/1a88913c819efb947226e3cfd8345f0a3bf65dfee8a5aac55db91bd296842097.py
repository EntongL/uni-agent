import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, OUT, R, N,
                         BLOCK_R: tl.constexpr, BLOCK_N: tl.constexpr):
    n_outer = tl.num_programs(0)
    cdiv_n = (N + BLOCK_N - 1) // BLOCK_N
    RPT = (R + n_outer - 1) // n_outer
    pid0 = tl.program_id(0)
    r_off = tl.arange(0, BLOCK_R)
    for r0 in tl.range(0, RPT):
        rmask = (r0 * n_outer + r_off) < R
        for n0 in tl.range(0, cdiv_n):
            n_off = n0 * BLOCK_N + tl.arange(0, BLOCK_N)
            mask = rmask[:, None] & (n_off[None, :] < N)
            base = (r0 * n_outer + r_off)[:, None] * N + n_off[None, :]
            x = tl.load(X + base, mask=mask, other=float("-inf")).to(tl.float32)
            ex = tl.exp(2.0 * x)
            t = (ex - 1.0) / (ex + 1.0)
            m = tl.max(t, 1)
            e = tl.exp(t - m[:, None])
            acc = tl.where(rmask[:, None], e, 0.0)
            tl.store(OUT + base, (acc / tl.sum(acc, 1)[:, None]).to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        R = x.shape[0] * x.shape[1]
        N = x.numel() // R
        x2 = x.view(R, N)
        out = torch.empty_like(x2)

        BLOCK_N = 256
        n_outer = 256
        BLOCK_R = triton.cdiv(R, n_outer)
        _tanh_softmax_kernel[(n_outer,)](x2, out, R, N,
                                         BLOCK_R=BLOCK_R, BLOCK_N=BLOCK_N)
        return out.view(shape)
