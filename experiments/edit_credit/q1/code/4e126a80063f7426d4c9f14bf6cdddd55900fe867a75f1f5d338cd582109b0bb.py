import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(
    x_ptr,
    out_ptr,
    pre_stride,
    post_stride,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Decompose the flat row index into pre/post coordinates along dim.
    post = pid % post_stride
    pre = pid // post_stride
    row_base = pre * pre_stride + post * post_stride

    offs = tl.arange(0, BLOCK)
    mask = offs < N
    base = x_ptr + row_base + offs
    x = tl.load(base, mask=mask, other=0.0)
    cs = tl.cumsum(x, axis=0) - 1.0
    tl.store(out_ptr + row_base + offs, cs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ndim = x.dim()
        N = x.shape[self.dim]
        post_stride = 1
        for i in range(self.dim + 1, ndim):
            post_stride *= x.shape[i]
        pre_stride = 1
        for i in range(0, self.dim):
            pre_stride *= x.shape[i]
        outer = pre_stride * post_stride

        out = torch.empty_like(x, dtype=self.dtype)
        BLOCK = triton.next_power_of_2(max(N, 1))
        _cumsum_sub_kernel[(outer,)](
            x, out, pre_stride, post_stride, N, BLOCK=BLOCK
        )
        return out
