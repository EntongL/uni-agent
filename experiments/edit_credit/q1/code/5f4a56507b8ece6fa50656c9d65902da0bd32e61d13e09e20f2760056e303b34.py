import torch
import triton
import triton.language as tl


# =====================================================================
# Operator: y = clip(flip(x, [0, 1]), -1.0, 1.0)
#
#   x: 4D tensor [d0, d1, d2, d3]
#   flip(x, [0, 1]) reverses axis 0 and axis 1:
#       x01[i, j, p, q] = x[d0-1-i, d1-1-j, p, q]
#   clip to [-1, 1].
#
# Strategy: only axes 0 and 1 are permuted.  We transpose those two
# logical axes to the OUTERMOST positions of a small [d0, d1, 1, 1] tile
# so that the inner (unflipped) axes d2, d3 stay contiguous on both the
# load and the store.  Each (i, j) tile covers a contiguous d2*d3 chunk.
#   out[(d0-1-i), (d1-1-j), p, q] = clip(x[i, j, p, q], -1, 1)
# Clip is implemented with tl.where so it is exactly the fp32 min/max
# comparison (bit-for-bit identical to torch.clip), never a rounded op.
# =====================================================================


@triton.jit
def _flip_clip_kernel(
    x_ptr, o_ptr,
    d0, d1, d2, d3,
    BLOCK_D2: tl.constexpr, BLOCK_D3: tl.constexpr,
):
    pid = tl.program_id(0)
    num_p = d0 * d1

    # Invert dim0/dim1 (the flipped axes).
    i = d0 - 1 - (pid // d1)
    j = d1 - 1 - (pid % d1)
    # Invert dim2/dim3 (the unflipped contiguous axes) within their block.
    p = d2 - 1 - (tl.arange(0, BLOCK_D2) // BLOCK_D3)
    q = d3 - 1 - (tl.arange(0, BLOCK_D2) % BLOCK_D3)

    x = tl.load(x_ptr + (i * d1 + j) * d2 * d3 + p * d3 + q)
    # out[(d0-1-i),(d1-1-j),p,q] -> contiguous address
    addr = ((d0 - 1 - i) * d1 + (d1 - 1 - j)) * d2 * d3 + p * d3 + q

    # Exact clip to [-1, 1]; tl.where never rounds, so it matches torch.clip.
    y = tl.where(x < -1.0, -1.0, tl.where(x > 1.0, 1.0, x))
    tl.store(o_ptr + addr, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        o = torch.empty_like(x)
        d0, d1, d2, d3 = x.shape
        b3 = triton.next_power_of_2(d3)
        b2 = triton.next_power_of_2(triton.cdiv(d2, b3))
        _flip_clip_kernel[(d0 * d1,)](
            x, o, d0, d1, d2, d3,
            BLOCK_D2=b2, BLOCK_D3=b3,
        )
        return o


def get_inputs():
    return [torch.randn(2, 3, 4, 5)]


def get_init_inputs():
    return []
