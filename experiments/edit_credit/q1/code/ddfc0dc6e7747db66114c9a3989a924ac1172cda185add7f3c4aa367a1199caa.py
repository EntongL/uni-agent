import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, OUT, R, N,
                         BLOCK_R: tl.constexpr, BLOCK_N: tl.constexpr):
    no = tl.num_programs(0)
    RPT = (R + no - 1) // no
    pid0 = tl.program_id(0)
    r_off = tl.arange(0, BLOCK_R)
    n_off = tl.arange(0, BLOCK_N)
    for r0 in tl.range(0, RPT):
        ridx = r0 * no + r_off
        rmask = ridx < R
        mask = rmask[:, None] & (n_off[None, :] < N)
        base = ridx[:, None] * N + n_off[None, :]
        x = tl.load(X + base, mask=mask, other=float("-inf")).to(tl.float32)
        e = tl.exp(2.0 * x)
        t = (e - 1.0) / (e + 1.0)
        # log-sum-exp of t = sum_j log(1 + exp(2 x_j))
        z = tl.sum(tl.exp(tl.log(e + 1.0)), 1)
        sm = tl.exp(t - z[:, None])
        tl.store(OUT + base, sm.to(OUT.dtype.element_ty), mask=mask)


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

        no = 256
        BLOCK_R = triton.cdiv(R, no)
        BLOCK_N = N
        _tanh_softmax_kernel[(no,)](x2, out, R, N,
                                    BLOCK_R=BLOCK_R, BLOCK_N=BLOCK_N)
        return out.view(shape)
