import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr, D1, D2, D3, N, R,
                        OBUF: tl.constexpr, XBUF: tl.constexpr):
    pid = tl.program_id(0)
    NPROG = tl.num_programs(0)
    start = pid * OBUF
    stop = start + OBUF
    if stop > N:
        stop = N

    offs_o = tl.arange(0, OBUF)
    for o in range(start, stop, OBUF):
        oc = o + offs_o
        omask = oc < stop
        i0 = oc // (D2 * D3)
        rem = oc % (D2 * D3)
        i2 = rem // D3
        i3 = rem % D3

        acc = tl.full((), float("-inf"), tl.float32)
        for j in tl.range(0, R):
            offs = tl.arange(0, XBUF)
            xmask = (offs < D1) & omask
            ptrs = x_ptr + (i0 * D1 + j * (D2 * D3) + i2 * D3 + i3) + offs
            val = tl.load(ptrs, mask=xmask, other=float("-inf"))
            acc = tl.maximum(acc, tl.max(val, 0))
        sig = 1.0 / (1.0 + tl.exp(-acc))
        tl.store(out_ptr + oc, sig.to(out_ptr.dtype.element_ty), mask=omask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        D0, D1, D2, D3 = x.shape
        out = torch.empty((D0, 1, D2, D3), dtype=x.dtype, device=x.device)
        N = D0 * D2 * D3
        XBUF = triton.next_power_of_2(D1)
        OBUF = 64
        _max_sigmoid_kernel[(256,)](x, out, D1, D2, D3, N, D1, OBUF, XBUF)
        return out
