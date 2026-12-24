import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_mul_kernel(x_ptr, param_ptr, out_ptr, multiplier,
                     n_rows, row_len, h_stride, BLOCK: tl.constexpr):
    # param is 2D of shape (H, W); x is (B, H, W); broadcast over batch.
    # x flat index: row = batch*H + h, col = w. param index = h*W + w.
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = n_rows * row_len
    for offset in range(pid * BLOCK, total, num_progs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < total
        row = idx // row_len
        col = idx % row_len
        h = row % h_stride
        p_idx = h * row_len + col
        x = tl.load(x_ptr + idx, mask=mask)
        p = tl.load(param_ptr + p_idx, mask=mask)
        result = tl.math.ceil(x) * p * multiplier
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, multiplier):
        super(ModelNew, self).__init__()
        self.multiplier = multiplier
        self.input_tensor = torch.nn.Parameter(torch.randn(input_size))

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        row_len = shape[-1]
        h_stride = shape[-2]
        n_rows = x.numel() // row_len
        BLOCK = 1024
        grid = (256,)
        _ceil_mul_kernel[grid](
            x, self.input_tensor, out, self.multiplier,
            n_rows, row_len, h_stride, BLOCK=BLOCK,
        )
        return out
