import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator: out = softmax(tanh(x), dim=1)   (inputs/outputs bf16)
#
# x is contiguous; dim=1 is the contiguous axis of length C.  Every element of
# x belongs to exactly one reduction group = one contiguous run of C elements
# (flat offsets [g*C, (g+1)*C)).  softmax(tanh(x)) reduces over that run, and
# the denominator (a sum of exps) is NOT determined by the other elements, so
# the full tanh + softmax reduction is computed in-kernel on every group.
#
# The whole reduction runs in float32 (loads are upcast in place, which is
# exact bf16->f32) so exp(t - max_t) does not underflow to zero for the bf16
# range of tanh ([-1, 1]); only the final division result is cast back to the
# output bf16 dtype.  tanh is built from the always-present tl.sigmoid:
#   tanh(x) = 2 * sigmoid(2x) - 1.
#
# Generic over rank 1..5: each group is one 1D tile of C values; the reduction
# over C is the only per-group work.  Programs stride over the groups with a
# fixed grid of 256 and loop tiles via tl.num_programs(0).
# ---------------------------------------------------------------------------

@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr, C, G, TILE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs_c = tl.arange(0, TILE)
    cmask = offs_c < C

    for g in range(pid, G, nprog):
        base = g * C
        # exact bf16 -> float32 upcast; do everything below in float32
        vals = tl.load(x_ptr + base + offs_c, mask=cmask, other=float("-inf")).to(tl.float32)
        t = 2.0 * tl.sigmoid(2.0 * vals) - 1.0
        m = tl.max(t)
        e = tl.exp(t - m)
        denom = tl.sum(e)
        out = e / denom
        tl.store(out_ptr + base + offs_c, out.to(tl.bfloat16), mask=cmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        ndim = len(shape)
        C = shape[1] if ndim >= 2 else 1

        if ndim == 1:
            G = 1
        elif ndim == 2:
            G = shape[0]
        elif ndim == 3:
            G = shape[0] * shape[2]
        elif ndim == 4:
            G = shape[0] * shape[2] * shape[3]
        else:  # ndim >= 5
            G = shape[0]
            for i in range(2, ndim):
                G *= shape[i]

        out = torch.empty_like(x)
        tile_c = triton.next_power_of_2(C)
        grid = (256,)
        _tanh_softmax_kernel[grid](x, out, C, G, TILE=tile_c)
        return out
