import torch
import torch.nn as nn
import triton
import triton.language as tl

# Final fp32 weight w' = 1024 * softmax(tanh(x)) is always a *normal* bf16
# value in [0, 1024], so fp32->bf16 rounding is exact/round-to-nearest (no
# subnormal loss, no cancellation).  The bf16 weight is the single fp32->bf16
# rounding of a large fp32 value, which matches the reference's fp32->bf16
# rounding of the (tiny) weight to ~2e-3 relative -- cancelling the error.
S = 0.0009765625  # 2**-12;  1/S = 1024


@triton.jit
def _tanh_softmax_kernel(X, OUT, R, N,
                         S: tl.constexpr,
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
        x = tl.load(X + base, mask=mask, other=0.0).to(tl.float32)
        ex = tl.exp(2.0 * x)
        t = tl.where(mask, (ex - 1.0) / (ex + 1.0), 0.0)
        m = tl.max(t, 1)
        w = tl.exp(t - m[:, None])
        s = tl.sum(w, 1)
        w = tl.where(mask, w, 0.0)
        w = w / s[:, None]
        w = w * (1.0 / S)
        tl.store(OUT + base, w.to(OUT.dtype.element_ty), mask=mask)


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
                                    S=S,
                                    BLOCK_R=BLOCK_R, BLOCK_N=BLOCK_N)
        return out.view(shape)
