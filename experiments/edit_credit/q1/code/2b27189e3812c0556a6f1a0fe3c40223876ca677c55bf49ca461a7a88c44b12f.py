import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    ax = tl.abs(x)
    is_inf = ax == float("inf")
    tl.store(Y + offs, is_inf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # detach is a no-op view (does not change values/grad-aside semantics);
        # isinf is a pure read-only op so we operate directly on the tensor storage.
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        x_contig = x.contiguous()
        out_contig = out.contiguous()
        N = x_contig.numel()
        if N == 0:
            return out
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isinf_kernel[grid](x_contig, out_contig, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.tensor([float("inf"), 1.0, float("inf")])
    return [x]


def get_init_inputs():
    return []
