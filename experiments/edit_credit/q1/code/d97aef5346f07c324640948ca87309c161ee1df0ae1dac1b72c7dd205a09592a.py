import torch
import triton
import triton.language as tl


@triton.jit
def _rem_eq_masked_fill_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    divide_by,
    mask_value,
    BLOCK_SIZE: tl.constexpr,
):
    block_start = tl.program_id(0) * BLOCK_SIZE
    block_offsets = block_start + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offsets < n_elements

    x = tl.load(x_ptr + block_offsets, mask=block_mask)
    xf = x.to(tl.float32)

    d = divide_by.to(tl.float32)
    mv = mask_value.to(tl.float32)

    # fmod via the '%' binary op (float '%' lowers to fmod; result carries sign of x).
    fm = xf % d
    # Convert fmod (sign of x) to torch.remainder (sign of divisor d):
    #   if fm != 0 and sign(fm) != sign(d): fm += d
    need_adj = (fm != 0.0) & ((fm < 0.0) != (d < 0.0))
    r = tl.where(need_adj, fm + d, fm)

    zero = tl.zeros((), r.dtype)
    res = tl.where(r == mv, zero, r)

    tl.store(out_ptr + block_offsets, res.to(out_ptr.dtype.element_ty), mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divide_by, mask_value):
        super().__init__()
        self.input_size = input_size
        self.divide_by = float(divide_by)
        self.mask_value = float(mask_value)

    def forward(self, x):
        x = x.contiguous()
        x_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()

        out = torch.empty_like(x_flat)

        BLOCK_SIZE = 128
        n_blocks = triton.cdiv(n_elements, BLOCK_SIZE)

        _rem_eq_masked_fill_kernel[(n_blocks,)](
            x_flat,
            out,
            n_elements,
            self.divide_by,
            self.mask_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out.reshape(x_shape)
