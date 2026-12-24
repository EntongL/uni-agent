import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(x_ptr, out_ptr, N, C, HW, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one (n, c) slice; mean over HW elements
    base = x_ptr + pid * HW
    acc = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for off in range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < HW
        vals = tl.load(base + idx, mask=mask, other=0.0)
        acc += tl.sum(vals)
    mean = acc / HW
    result = tl.math.isneginf(mean)
    tl.store(out_ptr + pid, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()
        self.mean_reduction = torch.nn.AvgPool2d(kernel_size=reduction_dim, stride=reduction_dim)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty((N, C), dtype=torch.bool, device=x.device)
        grid = (N * C,)
        _mean_isneginf_kernel[grid](x, out, N, C, HW, BLOCK=1024)
        return out
