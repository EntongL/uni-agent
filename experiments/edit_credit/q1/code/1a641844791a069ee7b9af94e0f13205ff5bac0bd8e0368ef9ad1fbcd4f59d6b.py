import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, OUT, R, N,
                         BLOCK_R: tl.constexpr, BLOCK_N: tl.constexpr):
    no = tl.num_programs(0)
    cdiv_n = (N + BLOCK_N - 1) // BLOCK_N
    RPT = (R + no - 1) // no
    pid0 = tl.program_id(0)
    r_off = tl.arange(0, BLOCK_R)
    n_off = tl.arange(0, BLOCK_N)
    for r0 in tl.range(0, RPT):
        ridx = r0 * no + r_off
        rmask = ridx < R
        acc_max = tl.full([BLOCK_R], float("-inf"), dtype=tl.float32)
        acc_sum = tl.zeros([BLOCK_R], dtype=tl.float32)
        for n0 in tl.range(0, cdiv_n):
            col = n0 * BLOCK_N + n_off
            mask = rmask[:, None] & (col[None, :] < N)
            base = ridx[:, None] * N + col[None, :]
            x = tl.load(X + base, mask=mask, other=float("-inf")).to(tl.float32)
            ex = tl.exp(2.0 * x)
            t = (ex - 1.0) / (ex + 1.0)
            tl.store(OUT + base, t.to(OUT.dtype.element_ty), mask=mask)
            t = tl.where(mask, t, float("-inf"))
            acc_max = tl.maximum(acc_max, tl.max(t, 1))
            acc_sum += tl.sum(tl.exp(t - acc_max[:, None]), 1)
        for n0 in tl.range(0, cdiv_n):
            col = n0 * BLOCK_N + n_off
            mask = rmask[:, None] & (col[None, :] < N)
            base = ridx[:, None] * N + col[None, :]
            t = tl.load(OUT + base, mask=mask, other=float("-inf")).to(tl.float32)
            s = tl.exp(t - acc_max[:, None]) / acc_sum[:, None]
            tl.store(OUT + base, s.to(OUT.dtype.element_ty), mask=mask)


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
        no = 256
        BLOCK_R = triton.cdiv(R, no)
        _tanh_softmax_kernel[(no,)](x2, out, R, N,
                                    BLOCK_R=BLOCK_R, BLOCK_N=BLOCK_N)
        return out.view(shape)
