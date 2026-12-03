import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(
    x_ptr, y_ptr,
    M, N,
    stride_xm, stride_xn,
    stride_ym, stride_yn,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    x_row = x_ptr + row * stride_xm
    y_row = y_ptr + row * stride_ym

    # Find max for numerical stability
    max_val = tl.full((1,), float('-inf'), dtype=tl.float32)
    for blk in range(0, tl.cdiv(N, BLOCK)):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs * stride_xn, mask=mask, other=float('-inf')).to(tl.float32)
        max_val = tl.maximum(max_val, tl.max(x, axis=0))

    # Compute exp(x - max) and sum
    exp_sum = 0.0
    for blk in range(0, tl.cdiv(N, BLOCK)):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs * stride_xn, mask=mask, other=float('-inf')).to(tl.float32)
        exp_val = tl.exp(x - max_val)
        exp_sum += tl.sum(exp_val, axis=0)

    # Store normalized result
    for blk in range(0, tl.cdiv(N, BLOCK)):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs * stride_xn, mask=mask, other=float('-inf')).to(tl.float32)
        exp_val = tl.exp(x - max_val)
        y = (exp_val / exp_sum).to(tl.float16)
        tl.store(y_row + offs * stride_yn, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.is_contiguous(), "Input must be contiguous"
        assert x.dtype == torch.float16, "Input must be FP16"
        assert x.dim() == 2, "Input must be 2D"

        M, N = x.shape
        y = torch.empty_like(x)

        BLOCK = 1024
        grid = (M,)

        softmax_kernel[grid](
            x, y,
            M, N,
            x.stride(0), x.stride(1),
            y.stride(0), y.stride(1),
            BLOCK=BLOCK,
        )

        return y