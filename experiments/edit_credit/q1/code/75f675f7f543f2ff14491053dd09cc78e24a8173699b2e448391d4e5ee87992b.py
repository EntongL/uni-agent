import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_multiply_kernel(x_ptr, out_ptr, input_dim, output_dim, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * input_dim
    offs = tl.arange(0, BLOCK)
    mask = offs < input_dim
    vals = tl.load(base + offs, mask=mask, other=float('-inf'))
    max_val = tl.max(vals)
    # index of first occurrence of max
    idx = tl.min(tl.where(vals == max_val, offs, input_dim))
    tl.store(out_ptr + row, idx * output_dim)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, output_dim):
        super(ModelNew, self).__init__()
        self.output_dim = output_dim
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
        grid = (x.shape[0],)
        _argmax_multiply_kernel[grid](
            x, out, self.input_dim, self.output_dim,
            BLOCK=triton.next_power_of_2(self.input_dim),
        )
        return out
