import triton
import triton.language as tl


@triton.jit
def act_silu(acc):
    return acc * tl.sigmoid(acc)
