import torch
import triton
import triton.language as tl


@triton.jit
def _mean_mul_scalar_kernel(
    x_ptr,          # contiguous input
    out_ptr,        # output (lead, 1, *tail)
    MID,            # x.shape[1]  (reduction axis, axis index 1)
    TAIL_ELEMS,     # product of trailing dims (unit when rank is 2)
    OUT_ELEMS,      # LEAD * TAIL_ELEMS
    multiplier,
    OUT_BLOCK: tl.constexpr,   # output elements handled by one program (power of two)
):
    pid = tl.program_id(0)
    offs_out = pid * OUT_BLOCK + tl.arange(0, OUT_BLOCK)
    in_bounds = offs_out < OUT_ELEMS

    # split flat output index into (lead_idx, tail_idx)
    lead_idx = offs_out // TAIL_ELEMS
    tail_idx = offs_out % TAIL_ELEMS
    # input flat index at mid-slice index zero of this (lead, tail) element
    base_in = lead_idx * (MID * TAIL_ELEMS) + tail_idx   # per output element
    stride_d = TAIL_ELEMS                                 # flat step per +1 along mid

    acc = tl.zeros((OUT_BLOCK,), dtype=x_ptr.dtype.element_ty)
    for d in tl.range(0, MID):
        idx = base_in + d * stride_d
        vals = tl.load(x_ptr + idx, mask=in_bounds, other=0.0)
        acc += vals

    res = (acc.to(tl.float32) / MID) * multiplier
    res = res.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_out, res, mask=in_bounds)


def _npow2_ge(n):
    # least power of two >= n, n >= 1, computed with bit ops only
    m = (n - 1)
    m |= m >> 1
    m |= m >> 2
    m |= m >> 4
    m |= m >> 8
    m |= m >> 16
    m |= m >> 32
    return m + 1


def _cdiv(a, b):
    return (a + b - 1) // b


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x):
        x = x.contiguous()
        lead = int(x.shape[0])
        mid = int(x.shape[1])
        numel = int(x.numel())
        out_elems = numel // mid          # lead * tail
        tail_elems = out_elems // lead    # tail

        # result layout (lead, 1, *tail); trailing dims carried straight through
        out = torch.empty((lead, 1) + tuple(x.shape[2:]), dtype=x.dtype, device=x.device)

        # Pick a power-of-two tile. Use one program spanning the whole (small)
        # output when it fits; else a fixed 256-wide tile, widened only when the
        # program count would pass the 65535 ceiling.
        whole = _npow2_ge(out_elems)
        if whole <= 256:
            OUT_BLOCK = whole
        else:
            OUT_BLOCK = 256
            while _cdiv(out_elems, OUT_BLOCK) > 65535:
                OUT_BLOCK = OUT_BLOCK << 1

        grid = (_cdiv(out_elems, OUT_BLOCK),)
        _mean_mul_scalar_kernel[grid](
            x, out,
            mid, tail_elems, out_elems,
            self.multiplier,
            OUT_BLOCK=OUT_BLOCK,
        )
        return out


def get_inputs():
    return [torch.randn(10, 3, 5, 5)]


def get_init_inputs():
    return [2.0]
