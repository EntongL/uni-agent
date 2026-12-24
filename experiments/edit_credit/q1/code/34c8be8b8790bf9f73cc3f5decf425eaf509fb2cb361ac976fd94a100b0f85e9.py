import torch
import triton
import triton.language as tl


@triton.jit
def _rem_eq_fill_kernel(
    X_ptr, OUT_ptr, SCALARS_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # SCALARS_ptr[0] = divide_by, SCALARS_ptr[1] = mask_value
    db = tl.load(SCALARS_ptr + 0)
    mv = tl.load(SCALARS_ptr + 1)

    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_elements
    x = tl.load(X_ptr + offs, mask=m, other=0.0)
    # torch.remainder(a,b) = a - b*floor(a/b)
    rem = x - db * tl.floor(x / db)
    hit = (rem == mv) & m
    res = tl.where(hit, tl.zeros((), dtype=x.dtype), rem)
    tl.store(OUT_ptr + offs, res, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divide_by, mask_value):
        super().__init__()
        self.input_size = input_size
        self._div = float(divide_by)
        self._mv = float(mask_value)

    def forward(self, x):
        x_dev = x.device
        scalars = torch.tensor([self._div, self._mv], dtype=x.dtype, device=x_dev)
        ori_shape = x.shape
        x_flat = x.reshape(-1).contiguous()
        n = x_flat.numel()
        out_flat = torch.empty_like(x_flat)
        BS = 32
        grid = (triton.cdiv(n, BS),)
        _rem_eq_fill_kernel[grid](
            x_flat, out_flat, scalars,
            n,
            BLOCK_SIZE=BS,
        )
        return out_flat.reshape(ori_shape)
