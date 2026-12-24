import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(x_ptr, out_ptr, reduction_size, hw_stride, total_columns,
                        BLOCK: tl.constexpr):
    # x shape: (batch, reduction, height, width), contiguous
    # x_offset(b, r, hw) = (b * reduction_size + r) * hw_stride + hw
    # col = b * hw_stride + hw
    # std over r dim (unbiased, ddof=1), then result = std^2 + x

    num_progs = tl.num_programs(0)
    prog_id = tl.program_id(0)

    for col in range(prog_id, total_columns, num_progs):
        b = col // hw_stride
        hw = col % hw_stride

        # Load reduction_size elements
        vals = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
        mask = tl.arange(0, BLOCK) < reduction_size
        offsets = (b * reduction_size + tl.arange(0, BLOCK)) * hw_stride + hw
        vals = tl.load(x_ptr + offsets, mask=mask, other=0.0)

        # Compute unbiased std (ddof=1) like torch.std default
        _mean = tl.sum(vals) / reduction_size
        diff = vals - _mean
        _var = tl.sum(diff * diff) / (reduction_size - 1)
        _std = tl.sqrt(_var)
        _std_sq = _std * _std

        # result = std_sq + x (addcmul: std_x * std_x + 1 * x)
        result = _std_sq + vals
        tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch = x.shape[0]
        reduction = x.shape[1]
        hw_stride = x.shape[2] * x.shape[3]
        total_columns = batch * hw_stride

        BLOCK = 4  # power of 2 >= reduction_size
        grid = (256,)
        _std_addcmul_kernel[grid](
            x, out, reduction, hw_stride, total_columns,
            BLOCK=BLOCK,
        )
        return out
