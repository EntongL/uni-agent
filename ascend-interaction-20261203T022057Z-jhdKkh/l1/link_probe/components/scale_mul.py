import triton
import triton.language as tl


@triton.jit
def scale_mul(x, factor):
    return x * factor
