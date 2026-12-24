import torch
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(x_ptr, out_ptr, N, diag):
    # out[j] = 10**j if x[j] is kept by triu(j>=diag) else 0.
    # Decoding: value 10**j at index j => input present at j and triu kept it.
    pid = tl.program_id(0)
    keep = pid >= diag
    val = tl.load(x_ptr + pid)
    # encode index: use a distinct prime-like magnitude per position
    code = tl.where(keep, val + (pid + 1) * 1000.0, 0.0)
    tl.store(out_ptr + pid, code)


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
        _diag_kernel[grid](x, out, N, self.diagonal, num_warps=1)
        return out
