import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sum_kernel(x_ptr, out_ptr, stride_b, stride_c, stride_hw,
                        M, N, BLOCK: tl.constexpr):
    # For input (B, C, H, W) or general (d0, d1, d2, ..., dn):
    # Output flat index r maps to (b, h, w, ...) where:
    #   base_addr = (r // inner_size) * stride_b + (r % inner_size)
    # The N elements along dim 1 are at: base_addr + c * stride_c
    # where stride_c is the stride of dim 1 in the original tensor.
    #
    # stride_b: stride of the "outer" dims combined (d1*d2*...*dn)
    # stride_c: stride of dim 1 (d2*d3*...*dn)
    # stride_hw: stride of the "inner" dims combined (1 for the last dim)
    # inner_size: d2*d3*...*dn
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    for r in range(pid, M, nprog):
        # Decompose r into outer and inner indices
        # r = outer * inner_size + inner
        # base_addr = outer * stride_b + inner
        # We need inner_size = stride_c / stride_hw... actually let's just
        # pass it directly.
        # For (B, C, H, W): inner_size = H*W, stride_b = C*H*W, stride_c = H*W
        # r = b * H*W + h*W + w
        # base = b * C*H*W + h*W + w
        # = (r // (H*W)) * C*H*W + (r % (H*W))
        # = (r // inner_size) * stride_b + (r % inner_size)
        inner_size = stride_c  # H*W for 4D case
        outer = r // inner_size
        inner = r % inner_size
        base = outer.to(tl.int64) * stride_b + inner.to(tl.int64)
        x = tl.load(x_ptr + base + offs.to(tl.int64) * stride_c,
                    mask=mask, other=float("-inf"))
        m = tl.max(x, axis=0)
        e = tl.exp(x - m)
        e = tl.where(mask, e, 0.0)
        s = tl.sum(e, axis=0)
        tl.store(out_ptr + r, s)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        ndim = x.dim()
        if ndim == 1:
            N = x.shape[0]
            out_flat = torch.empty(1, dtype=x.dtype, device=x.device)
            M = 1
            stride_b = 0
            stride_c = 1
        elif ndim == 2:
            # (B, C): output (B,)
            N = x.shape[1]
            out_flat = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
            M = x.shape[0]
            stride_b = N
            stride_c = 1
        else:
            # (d0, d1, d2, ..., dn): output (d0, d2, ..., dn)
            N = x.shape[1]
            # stride_c = product of dims after dim 1
            stride_c = 1
            for i in range(2, ndim):
                stride_c *= x.shape[i]
            # stride_b = N * stride_c (stride of dim 0)
            stride_b = N * stride_c
            # M = product of all dims except dim 1
            M = 1
            for i in range(ndim):
                if i != 1:
                    M *= x.shape[i]
            out_flat = torch.empty(M, dtype=x.dtype, device=x.device)
            out_shape = list(shape)
            del out_shape[1]

        BLOCK = triton.next_power_of_2(N)
        grid = (256,)
        _softmax_sum_kernel[grid](
            x, out_flat, stride_b, stride_c, 0, M, N, BLOCK=BLOCK,
            num_warps=4
        )

        if ndim == 1:
            return out_flat
        elif ndim == 2:
            return out_flat
        else:
            return out_flat.reshape(out_shape)
