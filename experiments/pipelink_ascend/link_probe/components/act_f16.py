import triton
import triton.language as tl


@triton.jit
def act_f16(acc):
    return acc.to(tl.float16)
