import triton
import triton.language as tl


@triton.jit
def scale_add(x, factor):
    return x + factor
