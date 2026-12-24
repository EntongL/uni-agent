import torch
import triton
import triton.language as tl


@triton.jit
def _isnan_isin_kernel(
    X_ptr, Y_ptr, T_ptr, OUT_ptr,
    total_elems,
    y_len,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask_off = offsets < total_elems

    x_val = tl.load(X_ptr + offsets, mask=mask_off, other=0.0)
    t_val = tl.load(T_ptr + offsets, mask=mask_off, other=0.0)

    # NaN check: x != x is True only for NaN
    isnan_t = (t_val != t_val)

    # Check if x_val is in y (y is a small 1D tensor)
    in_y = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
    for i in range(y_len):
        y_val = tl.load(Y_ptr + i)
        in_y = in_y | (x_val == y_val)

    result = in_y | isnan_t
    tl.store(OUT_ptr + offsets, result, mask=mask_off)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.randn(tensor_shape))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_flat = x.reshape(-1)
        t_flat = self.tensor.reshape(-1)
        total_elems = x_flat.numel()
        y_len = y.numel()

        out = torch.empty(total_elems, device=x.device, dtype=torch.bool)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elems, BLOCK_SIZE),)

        _isnan_isin_kernel[grid](
            x_flat, y, t_flat, out,
            total_elems,
            y_len,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out.reshape(x.shape)
