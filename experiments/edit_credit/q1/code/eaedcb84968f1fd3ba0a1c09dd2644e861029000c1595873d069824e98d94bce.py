import torch
import triton
import triton.language as tl


@triton.jit
def _clone_repeat_interleave_kernel(
    src_ptr, dst_ptr,
    src_inner, dst_inner,
    src_stride0, dst_stride0,
    M, R,
    BLOCK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)

    col0 = pid_c * BLOCK
    offs_c = col0 + tl.arange(0, BLOCK)
    mask_c = offs_c < src_inner

    r = pid_m % R
    s = pid_m // R

    src_off = s * src_stride0 + offs_c
    dst_off = pid_m * dst_stride0 + offs_c

    mask = mask_c
    vals = tl.load(src_ptr + src_off, mask=mask)
    tl.store(dst_ptr + dst_off, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = self.repeat_times
        ndim = x.dim()
        M = x.shape[0]
        inner = 1
        for d in x.shape[1:]:
            inner *= d

        out = torch.empty((M * R,) + tuple(x.shape[1:]), dtype=x.dtype, device=x.device)

        # contiguous strides in elements
        src_stride0 = inner
        dst_stride0 = inner

        BLOCK = 128
        grid = (M * R, triton.cdiv(inner, BLOCK))
        _clone_repeat_interleave_kernel[grid](
            x, out,
            inner, inner,
            src_stride0, dst_stride0,
            M, R,
            BLOCK=BLOCK,
        )
        return out
