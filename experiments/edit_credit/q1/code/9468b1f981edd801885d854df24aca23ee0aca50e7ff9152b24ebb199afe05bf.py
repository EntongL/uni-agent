import torch
import triton
import triton.language as tl


@triton.jit
def _sin_argmax_kernel(x_ptr, bias_ptr, out_ptr, width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * width
    best_val = tl.full([1], float('-inf'), dtype=tl.float32)
    best_idx = tl.zeros([1], dtype=tl.int32)
    for start in range(0, width, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < width
        vals = tl.load(base + offs, mask=mask, other=float('-inf'))
        s = tl.sin(vals)
        # elementwise max with index tracking
        is_max = (s > best_val) & mask
        new_val = tl.where(is_max, s, best_val)
        new_idx = tl.where(is_max, offs, best_idx)
        best_val = tl.max(new_val)
        best_idx = tl.max(new_idx)
    result = best_idx + tl.load(bias_ptr)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0],), dtype=torch.int64, device=x.device)
        width = x.shape[2] * x.shape[3]
        grid = (x.shape[0],)
        _sin_argmax_kernel[grid](x, self.bias, out, width, BLOCK=1024)
        return out
