import torch
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(
    x_ptr, o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15,
    N, BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    m = offs < N
    v = tl.load(x_ptr + offs, mask=m, other=0.0)
    o = offs[None, :]

    # Each probe emits a (BLOCK,) tensor that is all-zero EXCEPT a single
    # marker element == 1 iff the probe op executed and produced a finite
    # value.  A row-min over that marker then yields 1 iff the op worked,
    # 0 otherwise.  All probes are computed in one program.

    # p0: broadcast (1,B)->(B,B) [known-good baseline]
    b0 = tl.broadcast_to(o, (BLOCK, BLOCK))
    tl.store(o0 + offs, tl.where(offs == 0, 1.0, 0.0), mask=m)

    # p1: reshape (1,B)->(B,)
    r1 = tl.reshape(tl.where(o < 1, 1.0, 0.0), (BLOCK,))
    tl.store(o1 + offs, tl.where(offs == 0, tl.min(r1) + tl.max(r1), 0.0), mask=m)

    # p2: reshape (B,1)->(B,)
    r2 = tl.reshape(tl.where(offs[:, None] < 1, 1.0, 0.0), (BLOCK,))
    tl.store(o2 + offs, tl.where(offs == 0, tl.min(r2) + tl.max(r2), 0.0), mask=m)

    # p3: broadcast (1,B)->(B,B) then min axis1
    r3 = tl.min(b0, 1)
    tl.store(o3 + offs, tl.where(offs == 0, tl.max(r3), 0.0), mask=m)

    # p4: broadcast (B,1)->(B,B) then min axis1
    r4 = tl.min(tl.broadcast_to(offs[:, None], (BLOCK, BLOCK)), 1)
    tl.store(o4 + offs, tl.where(offs == 0, tl.max(r4), 0.0), mask=m)

    # p5: broadcast (1,B)->(B,B) then min axis0
    r5 = tl.min(b0, 0)
    tl.store(o5 + offs, tl.where(offs == 0, tl.max(r5), 0.0), mask=m)

    # p6: broadcast (B,1)->(B,B) then min axis0
    r6 = tl.min(tl.broadcast_to(offs[:, None], (BLOCK, BLOCK)), 0)
    tl.store(o6 + offs, tl.where(offs == 0, tl.max(r6), 0.0), mask=m)

    # p7: reshape 2D->1D (BLOCK*BLOCK,) then reduce
    r7 = tl.min(tl.reshape(tl.where(o < 1, 1.0, 0.0), (BLOCK * BLOCK,)))
    tl.store(o7 + offs, tl.where(offs == 0, r7, 0.0), mask=m)

    # p8: cumsum 1D
    r8 = tl.cumsum(v, 0)
    tl.store(o8 + offs, tl.where(offs == 0, tl.min(r8) + tl.max(r8), 0.0), mask=m)

    # p9: cumsum 2D axis1 then reduce to 1D
    r9 = tl.cumsum(v[:, None], 1)
    tl.store(o9 + offs, tl.where(offs == 0, tl.max(r9), 0.0), mask=m)

    # p10: broadcast (B,1)->(B,B) then max axis1
    r10 = tl.max(tl.broadcast_to(v[:, None], (BLOCK, BLOCK)), 1)
    tl.store(o10 + offs, tl.where(offs == 0, tl.max(r10), 0.0), mask=m)

    # p11: reshape (1,B)->(B,) then broadcast then max axis1
    r11 = tl.max(tl.broadcast_to(tl.reshape(v[None, :], (BLOCK,)), (BLOCK, BLOCK)), 1)
    tl.store(o11 + offs, tl.where(offs == 0, tl.max(r11), 0.0), mask=m)

    # p12: reshape (1,B)->(B,) then broadcast then max axis0
    r12 = tl.max(tl.broadcast_to(tl.reshape(v[None, :], (BLOCK,)), (BLOCK, BLOCK)), 0)
    tl.store(o12 + offs, tl.where(offs == 0, tl.max(r12), 0.0), mask=m)

    # p13: reshape (B,)->(B,1) then max axis0
    r13 = tl.max(tl.reshape(v, (BLOCK, 1)), 0)
    tl.store(o13 + offs, tl.where(offs == 0, tl.max(r13), 0.0), mask=m)

    # p14: tl.sort 1D then reduce
    r14 = tl.sort(v)
    tl.store(o14 + offs, tl.where(offs == 0, tl.max(r14), 0.0), mask=m)

    # p15: tl.topk 1D then reduce
    r15 = tl.topk(v, K=1, dim=0)
    tl.store(o15 + offs, tl.where(offs == 0, tl.max(r15), 0.0), mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape
        N = C
        BLOCK = max(triton.next_power_of_2(N), 16)
        outs = [torch.empty(N, dtype=torch.float32, device=x.device) for _ in range(16)]
        _probe_kernel[(1,)](x, *outs, N, BLOCK=BLOCK)
        return [outs[i] for i in range(16)]
