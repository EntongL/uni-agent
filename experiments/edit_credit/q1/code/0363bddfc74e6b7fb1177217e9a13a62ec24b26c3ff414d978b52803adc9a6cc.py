import torch
import triton
import triton.language as tl


_FP32_MAX = tl.constexpr(3.4028234663852886e38)


@triton.jit
def _isinf32(v):
    return (v > _FP32_MAX) | (v < -_FP32_MAX)


@triton.jit
def _select_pow(x, e_int, p2, p3, p4, p5, p6, p7, p8, gen):
    r = gen
    r = tl.where(e_int == 1, x, r)
    r = tl.where(e_int == 2, p2, r)
    r = tl.where(e_int == 3, p3, r)
    r = tl.where(e_int == 4, p4, r)
    r = tl.where(e_int == 5, p5, r)
    r = tl.where(e_int == 6, p6, r)
    r = tl.where(e_int == 7, p7, r)
    r = tl.where(e_int == 8, p8, r)
    return r


@triton.jit
def _pow_where_isinf_kernel(X, Y, n_elements, exponent, e_int, use_int, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)

    # Straight-line left-fold multiply chain: pk == x folded k times.
    # p2 == x*x matches torch.pow(x,2) bit-exactly; general pk tracks powf within a ulp.
    p2 = x * x
    p3 = p2 * x
    p4 = p3 * x
    p5 = p4 * x
    p6 = p5 * x
    p7 = p6 * x
    p8 = p7 * x

    # General non-integer / out-of-range path via exp2(exponent * log2(x)).
    gen = tl.exp2(exponent * tl.log2(x))

    powered = _select_pow(x, e_int, p2, p3, p4, p5, p6, p7, p8, gen)
    powered = tl.where(use_int == 1, powered, gen)

    inf_mask = _isinf32(powered)
    powered = tl.where(inf_mask, 0.0, powered)

    tl.store(Y + offs, powered, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, exponent):
        super().__init__()
        self.exponent = float(exponent)

    def forward(self, x):
        expf = self.exponent
        orig_dtype = x.dtype
        compute_src = x.contiguous().to(torch.float32)
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n_elements = x.numel()

        ei = int(round(expf))
        use_int = (expf > 0.0) and (expf == float(ei)) and (1 <= ei <= 8)
        flag = 1 if use_int else 0
        e_int_arg = ei if use_int else 0

        BLOCK_SIZE = 1024
        n_blocks = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid = (n_blocks,)
        _pow_where_isinf_kernel[grid](
            compute_src, out, n_elements, expf, e_int_arg, flag, BLOCK_SIZE=BLOCK_SIZE
        )
        return out.to(orig_dtype)
