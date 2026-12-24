import torch
import triton
import triton.language as tl


@triton.jit
def _triu_roll_kernel(x_ptr, out_ptr, N, stride_shift, diagonal):
    # The NPU torch.triu / torch.roll act on the flattened (1-D) tensor.
    # y[j] = triu.flat[(j - shift) % N], where triu.flat[i] = x[i] if i >= diagonal else 0
    pid = tl.program_id(0)
    src = (pid - stride_shift) % N
    keep = src >= diagonal
    val = tl.load(x_ptr + src)
    out = tl.where(keep, val, 0.0)
    tl.store(out_ptr + pid, out)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, stride, diagonal):
        super().__init__()
        self.stride = stride
        self.diagonal = diagonal

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.zeros_like(x)
        grid = (N,)
        _triu_roll_kernel[grid](x, out, N, self.stride, self.diagonal, num_warps=1)
        return out
