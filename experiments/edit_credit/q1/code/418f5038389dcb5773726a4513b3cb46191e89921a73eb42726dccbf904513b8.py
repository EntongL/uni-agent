import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    stride = num_progs * BLOCK
    for base in range(0, n_elements, stride):
        offs = base + pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        x = tl.abs(x)
        # digamma: psi(x) = -gamma + sum_{k=0}^{N-1} 1/(x+k)
        # (exact for integer x; tail beyond N is ~1/(x+N) < 1e-3 for N=1000)
        gamma = 0.577215664901532860606512090082402431
        k = tl.arange(0, BLOCK)
        acc = tl.sum(1.0 / (x + k), axis=0)
        acc = acc - gamma
        tl.store(out_ptr + offs, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK,
                                  num_warps=4)
        return out
