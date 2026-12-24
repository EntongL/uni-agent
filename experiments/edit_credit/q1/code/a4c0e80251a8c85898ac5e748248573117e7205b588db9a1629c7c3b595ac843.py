import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_all_kernel(
    x_ptr, out_ptr,
    rows, cols, repeat,
    BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    r_off = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    c_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    r_mask = r_off < rows
    c_mask = c_off < cols

    # gather the base row once; repeat_interleave just repeats the same value,
    # so all(repeated) == (value != 0) for each column.
    base = tl.load(x_ptr + r_off[:, None] * cols + c_off[None, :],
                   mask=r_mask[:, None] & c_mask[None, :], other=1.0)

    # emulate all-reduce across the repeated copies: AND of the boolean value.
    # Since each copy is identical, the result is simply (base != 0) as a bool.
    result = (base != 0)

    out_off = r_off[:, None] * cols + c_off[None, :]
    tl.store(out_ptr + out_off, result.to(out_ptr.dtype.element_ty),
             mask=r_mask[:, None] & c_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_interleave_amount, reduction_dim):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.repeat_interleave_amount = repeat_interleave_amount
        self.reduction_dim = reduction_dim

    def forward(self, x):
        x = x.contiguous()
        if self.reduction_dim == 0:
            rows, cols = x.shape
            out = torch.empty((rows, cols), device=x.device, dtype=torch.bool)
            grid = (triton.cdiv(rows, 8), triton.cdiv(cols, 32))
            _repeat_all_kernel[grid](
                x, out, rows, cols, self.repeat_interleave_amount,
                BLOCK_R=8, BLOCK_C=32,
            )
        else:
            # general fallback path for other reduction dims
            x = torch.repeat_interleave(x, self.repeat_interleave_amount,
                                        dim=self.reduction_dim)
            out = torch.all(x, dim=self.reduction_dim)
        return out
