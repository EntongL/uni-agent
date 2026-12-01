import triton
import triton.language as tl


@triton.jit
def act_relu(acc):
    return tl.maximum(acc, 0)
