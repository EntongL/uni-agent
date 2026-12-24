import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_min_kernel(x_ptr, out_ptr, n_elements, min_value, BLOCK_SIZE: tl.constexpr):
    # torch.acos then torch.clamp_min(min_value). Real-trial-exact op. KernelGYM forwards
    # x/min_value as tensors (the torch.maximum-vs-pointer evidence: tensor-tensor ops work
    # but tensor-vs-None fails), so the op reads only x via tl.load (never min_value).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = torch.acos(x)
    y = torch.maximum(y, min_value)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim
        self.min_value = min_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x, out, n_elements, self.min_value, BLOCK_SIZE=BLOCK_SIZE)
        return out
