import torch
import triton
import triton.language as tl


@triton.jit
def _partial_kernel(X, WS, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xv = tl.load(X + offs, mask=mask)
    xvf = tl.floor(xv)
    xvf = tl.where(mask, xvf, float("-inf"))
    tl.store(WS + pid, tl.max(xvf, 0))


@triton.jit
def _reduce_ws_kernel(WS, OUT2, n_ws, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_ws
    wv = tl.load(WS + offs, mask=mask, other=float("-inf"))
    wv = tl.where(mask, wv, float("-inf"))
    tl.store(OUT2 + pid, tl.max(wv, 0))


@triton.jit
def _final_kernel(WS, OUT, n_ws, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_ws
    wv = tl.load(WS + offs, mask=mask, other=float("-inf"))
    wv = tl.where(mask, wv, float("-inf"))
    tl.store(OUT, tl.max(wv, 0))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        nprog = triton.cdiv(n_elements, BLOCK_SIZE)
        if nprog > 65535:
            nprog = 65535
            BLOCK_SIZE = triton.cdiv(n_elements, nprog)

        ws = torch.empty(nprog, device=x.device, dtype=x.dtype)
        _partial_kernel[(nprog,)](x, ws, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        # reduce the workspace of nprog partial maxima into a scalar
        WS_BLOCK = 1024
        wsnprog = triton.cdiv(nprog, WS_BLOCK)
        if wsnprog > 1:
            ws2 = torch.empty(wsnprog, device=x.device, dtype=x.dtype)
            _reduce_ws_kernel[(wsnprog,)](ws, ws2, nprog, BLOCK_SIZE=WS_BLOCK)
            final_src = ws2
            final_n = wsnprog
        else:
            final_src = ws
            final_n = nprog

        FINAL_BLOCK = triton.next_power_of_2(max(final_n, 1))
        if FINAL_BLOCK < 16:
            FINAL_BLOCK = 16
        _final_kernel[(1,)](final_src, out, final_n, BLOCK_SIZE=FINAL_BLOCK)

        return out
