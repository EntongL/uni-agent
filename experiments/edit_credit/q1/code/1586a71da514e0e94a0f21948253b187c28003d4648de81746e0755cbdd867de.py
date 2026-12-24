import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    src_ptr,
    dst_ptr,
    R,
    S0, S1,
    C,
    BLOCK_SIZE: tl.constexpr,
):
    # src flat index = ((o0*S1 + o1)*S2 + c), S2 = C
    # dst flat index = (r*S0 + o0)*S1*C + o1*C + c
    pid = tl.program_id(0)
    r = pid % R
    o0 = (pid // R) % S0
    o1 = pid // (R * S0)

    base_src = (o0 * S1 + o1) * C
    base_dst = (r * S0 + o0) * S1 * C + o1 * C

    offs = tl.arange(0, BLOCK_SIZE)
    for i in tl.range(0, C, BLOCK_SIZE):
        val = tl.load(src_ptr + base_src + i + offs)
        tl.store(dst_ptr + base_dst + i + offs, val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        R = self.repeat_times
        out = torch.empty([R * shape[0]] + shape[1:], dtype=x.dtype, device=x.device)

        ndim = len(shape)
        S0 = shape[0]
        S1 = shape[1] if ndim >= 2 else 1
        C = x.numel() // S0 // S1
        grid = (R * S0 * S1,)

        BLOCK_SIZE = min(triton.next_power_of_2(C), 1024)
        _repeat_interleave_kernel[grid](
            x, out, R, S0, S1, C,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
