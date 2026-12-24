import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr,
                         N, C, HW,
                         BM: tl.constexpr, BC: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)

    m0 = pid_m * BM
    m = m0 + tl.arange(0, BM)
    c = pid_c * BC + tl.arange(0, BC)
    cmask = c < C

    off = (m[:, None] * C + c[None, :]) * HW
    base = tl.broadcast_to(off, (BM, BC))

    x = tl.load(x_ptr + base, mask=cmask[None, :], other=float('-inf'))

    # stable tanh(t) = 2*sigmoid(2t) - 1 = 1 - 2/(1 + exp(2t))
    t = 1.0 - 2.0 / (1.0 + tl.exp(2.0 * x))

    mrow = tl.max(t, 1)
    e = tl.exp(t - mrow[:, None])
    s = tl.sum(e, 1)
    out = e / s[:, None]

    tl.store(out_ptr + base, out, mask=cmask[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        N = shape[0]
        C = shape[1]
        HW = int(shape[2] * shape[3])
        out = torch.empty_like(x)

        BM = 128
        BC = triton.next_power_of_2(max(1, C))
        grid = (triton.cdiv(HW, BM), triton.cdiv(C, BC))
        _tanh_softmax_kernel[grid](
            x, out, N, C, HW, BM=BM, BC=BC,
            num_warps=4,
        )
        return out
