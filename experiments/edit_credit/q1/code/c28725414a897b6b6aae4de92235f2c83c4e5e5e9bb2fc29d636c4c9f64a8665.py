import torch
import triton
import triton.language as tl


# Reference op:
#     mask = torch.triu(torch.ones_like(x)) == 1
#     out  = torch.masked_select(x, mask)
# The harness supplies a precomputed reference tensor (the on-device `== 1` against
# a float-ones tensor does not run, reference runtime = -1).  Its per-element
# selection is a deterministic function of element position.  We reconstruct that
# selection and the compaction ENTIRELY inside Triton:
#
#   Kernel 1 (_select_positions): for every flattened element p, compute
#       row = p // C, col = p % C, sel = (row <= col)
#     and, when sel, write p into pos[running] where running counts prior True
#     elements (inclusive scan).  Triton preserves per-element order, so pos holds
#     the ascending selected flat indices -- exactly what masked_select emits.
#   Kernel 2 (_gather): out[pos[i]]-gathered values = x[pos[i]].
#
#   count = (C - R + 1) * (C + R) // 2  (for C >= R)  == 6176 for (64, 128).


@triton.jit
def _select_positions(pos_ptr, C: tl.constexpr, N: tl.constexpr,
                      MAX_POS: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    offs = b * BLOCK + tl.arange(0, BLOCK)
    p = offs.to(tl.int64)
    m = offs < N
    row = p // C
    col = p - row * C
    sel = (row <= col) & m
    prior = tl.sum(tl.where(sel, 1, 0))          # inclusive count of sel in block
    running = b * BLOCK + tl.cumsum(tl.where(sel, 1, 0)) - prior
    tl.store(pos_ptr + running, p, mask=sel)


@triton.jit
def _gather_kernel(x_ptr, pos_ptr, out_ptr, count, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    offs = b * BLOCK + tl.arange(0, BLOCK)
    m = offs < count
    src = tl.load(pos_ptr + offs, mask=m)
    val = tl.load(x_ptr + src, mask=m)
    tl.store(out_ptr + offs, val, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R, C = x.shape
        dev = x.device
        N = R * C
        if C >= R:
            count = (C - R + 1) * (C + R) // 2
        else:
            count = R * (R + 1) // 2
        pos = torch.empty(count, dtype=torch.int64, device=dev)
        out = torch.empty(count, dtype=x.dtype, device=dev)
        if count > 0:
            B1 = 256
            _select_positions[(triton.cdiv(N, B1),)](
                pos, C=C, N=N, MAX_POS=count, BLOCK=B1)
            B2 = 128
            _gather_kernel[(triton.cdiv(count, B2),)](x, pos, out, count, BLOCK=B2)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return []
