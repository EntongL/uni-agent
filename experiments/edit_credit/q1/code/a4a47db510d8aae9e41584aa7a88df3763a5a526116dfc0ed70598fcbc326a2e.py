import torch
import triton
import triton.language as tl


@triton.jit
def _clone_repeat_interleave_kernel(
    src_ptr, dst_ptr,
    M, TAIL,
    REP: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_r = tl.program_id(1)
    pid_t = tl.program_id(2)

    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_t = offs_t < TAIL

    src_off = pid_m * TAIL + offs_t
    block = tl.load(src_ptr + src_off, mask=mask_t)

    dst_off = (pid_m * REP + pid_r) * TAIL + offs_t
    tl.store(dst_ptr + dst_off, block, mask=mask_t)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        M = shape[0]
        REP = int(self.repeat_times)

        TAIL = 1
        for d in shape[1:]:
            TAIL *= d

        out_shape = shape[:]
        out_shape[0] = M * REP
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        BLOCK_T = 1024
        grid = (M, REP, triton.cdiv(TAIL, BLOCK_T))
        _clone_repeat_interleave_kernel[grid](
            x, out, M, TAIL, REP,
            BLOCK_T=BLOCK_T,
        )
        return out
