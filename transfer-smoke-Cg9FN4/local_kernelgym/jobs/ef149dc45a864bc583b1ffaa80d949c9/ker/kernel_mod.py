import torch
import triton
import triton.language as tl


@triton.jit
def row_center_kernel(
    x_ptr, y_ptr, M, N,
    stride_xm, stride_xn, stride_ym, stride_yn,
    num_blocks, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    x_row = x_ptr + row * stride_xm
    y_row = y_ptr + row * stride_ym

    # First pass: compute sum
    acc = 0.0
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs * stride_xn, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(x, axis=0)

    mean = acc / N

    # Second pass: subtract mean and store
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs * stride_xn, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean).to(tl.float16)
        tl.store(y_row + offs * stride_yn, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.BLOCK = 1024

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.is_contiguous()
        assert x.dtype == torch.float16
        m, n = x.shape
        y = torch.empty_like(x)
        num_blocks = triton.cdiv(n, self.BLOCK)
        row_center_kernel[(m,)](
            x, y, m, n,
            x.stride(0), x.stride(1), y.stride(0), y.stride(1),
            num_blocks, BLOCK=self.BLOCK,
        )
        return y