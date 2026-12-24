import torch
import triton
import triton.language as tl


@triton.jit
def _clone_repeat_interleave_kernel(
    src_ptr, dst_ptr,
    M, TAIL,
    REP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_t = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)

    # source element (m, t): src[m, j, k, l]
    src_off = offs_m[:, None] * TAIL + offs_t[None, :]
    mask_m = offs_m < M
    mask_t = offs_t < TAIL
    mask = mask_m[:, None] & mask_t[None, :]

    block = tl.load(src_ptr + src_off, mask=mask)

    # write REP copies along dim 0: dst[(m*REP+r), j, k, l] = src[m, j, k, l]
    base_off = offs_m[:, None] * (REP * TAIL) + offs_t[None, :]
    for r in tl.static_range(REP):
        dst_off = base_off + r * TAIL
        tl.store(dst_ptr + dst_off, block, mask=mask)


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
        BLOCK_M = 4
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(TAIL, BLOCK_T))
        _clone_repeat_interleave_kernel[grid](
            x, out, M, TAIL, REP,
            BLOCK_M=BLOCK_M, BLOCK_T=BLOCK_T,
        )
        return out
