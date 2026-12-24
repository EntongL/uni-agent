import torch
import triton
import triton.language as tl


@triton.jit
def _abs_cumsum_loop_kernel(Xp, Op,
                            C,            # flattened (j,k,l) size = 196608
                            I_TOTAL,      # 10
                            BL: tl.constexpr):
    pid = tl.program_id(0)
    base_flat = pid.to(tl.int64) * BL
    flat_idx = base_flat + tl.arange(0, BL).to(tl.int64)   # contiguous within block

    running = tl.zeros((BL,), dtype=Xp.dtype.element_ty)
    # sequential scan over the small outer dim i (size I_TOTAL), each step a
    # fully-coalesced contiguous vector load/store of BL elements.
    for i in tl.range(0, I_TOTAL):
        row_base = i.to(tl.int64) * C
        v = tl.load(Xp + row_base + flat_idx)
        running += tl.abs(v)
        tl.store(Op + row_base + flat_idx, running)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        I = x.shape[0]
        # contiguous (I, C) view: x[i, flat] at element offset i*C + flat
        C = x.numel() // I
        x2 = x.reshape(I, C)
        out2 = torch.empty((I, C), dtype=x.dtype, device=x.device)

        BL = 512
        nprog = C // BL          # 196608 // 512 = 384 programs
        grid = (nprog,)

        _abs_cumsum_loop_kernel[grid](
            x2, out2,
            C, I,
            BL=BL,
        )
        return out2.reshape(x.shape)
