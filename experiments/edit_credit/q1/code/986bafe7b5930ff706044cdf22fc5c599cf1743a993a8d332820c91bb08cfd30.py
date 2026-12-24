import torch
import triton
import triton.language as tl


@triton.jit
def _clone_repeat_interleave_kernel(
    src_ptr, dst_ptr,
    TAIL,
    REP: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_f = tl.program_id(0)
    pid_r = tl.program_id(1)
    pid_t = tl.program_id(2)

    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_t = offs_t < TAIL

    # pid_f = m * REP + r  -> source row m = pid_f // REP
    m = pid_f // REP
    src_off = m * TAIL + offs_t
    block = tl.load(src_ptr + src_off, mask=mask_t)

    dst_off = pid_f * TAIL + offs_t
    tl.store(dst_ptr + dst_off, block, mask=mask_t)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        REP = int(self.repeat_times)

        TAIL = x.numel() // M
        out_shape = list(x.shape)
        out_shape[0] = M * REP
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        BLOCK_T = 1024
        grid = (M * REP, REP, triton.cdiv(TAIL, BLOCK_T))
        _clone_repeat_interleave_kernel[grid](
            x, out, TAIL, REP,
            BLOCK_T=BLOCK_T,
        )
        return out
