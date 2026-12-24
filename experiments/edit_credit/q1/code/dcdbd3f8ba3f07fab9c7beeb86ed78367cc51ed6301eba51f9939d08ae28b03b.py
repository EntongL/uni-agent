import torch
import triton
import triton.language as tl


@triton.jit
def _mean_mul_scalar_kernel(
    x_ptr,          # contiguous input
    out_ptr,        # output (lead, 1, *tail)
    LEAD,           # x.shape[0]
    MID,            # x.shape[1]  (reduction dim = 1)
    TAIL_ELEMS,     # product(x.shape[2:])
    OUT_ELEMS,      # LEAD * TAIL_ELEMS
    multiplier,
    OUT_BLOCK: tl.constexpr,   # output elements per program
):
    pid = tl.program_id(0)
    offs_out = pid * OUT_BLOCK + tl.arange(0, OUT_BLOCK)
    in_bounds = offs_out < OUT_ELEMS

    # decompose flat output index into (lead_idx, tail_idx)
    lead_idx = offs_out // TAIL_ELEMS
    tail_idx = offs_out % TAIL_ELEMS
    # input flat index for mid-slice d=0 of this (lead, tail) element
    base_in = lead_idx * (MID * TAIL_ELEMS) + tail_idx   # per output element
    stride_d = TAIL_ELEMS                                 # flat step per +1 in mid

    acc = tl.zeros((OUT_BLOCK,), dtype=x_ptr.dtype.element_ty)
    for d in tl.range(0, MID):
        idx = base_in + d * stride_d
        vals = tl.load(x_ptr + idx, mask=in_bounds, other=0.0)
        acc += vals

    res = (acc.to(tl.float32) / MID) * multiplier
    res = res.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_out, res, mask=in_bounds)


def _npow2(n):
    # smallest power of two >= n (n >= 1)
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        lead = int(shape[0])
        mid = int(shape[1])
        tail_elems = 1
        for s in shape[2:]:
            tail_elems *= int(s)
        out_elems = lead * tail_elems

        out = torch.empty((lead, 1) + tuple(int(s) for s in shape[2:]),
                          dtype=x.dtype, device=x.device)

        # Tile of output elements per program. Prefer one tile covering the whole
        # (small) output when it fits a power-of-two lane count <= 256; otherwise
        # a fixed 256-wide tile looping over programs. Keep grid <= 65535.
        MAX_PROG = 65535
        whole = _npow2(max(1, out_elems))
        if whole <= 256:
            OUT_BLOCK = whole                       # single program handles it all
        else:
            OUT_BLOCK = 256
            if triton.cdiv(out_elems, OUT_BLOCK) > MAX_PROG:
                OUT_BLOCK = _npow2(triton.cdiv(out_elems, MAX_PROG))

        grid = (triton.cdiv(out_elems, OUT_BLOCK),)
        _mean_mul_scalar_kernel[grid](
            x, out,
            lead, mid, tail_elems, out_elems,
            self.multiplier,
            OUT_BLOCK=OUT_BLOCK,
        )
        return out


def get_inputs():
    return [torch.randn(10, 3, 5, 5)]


def get_init_inputs():
    return [2.0]
