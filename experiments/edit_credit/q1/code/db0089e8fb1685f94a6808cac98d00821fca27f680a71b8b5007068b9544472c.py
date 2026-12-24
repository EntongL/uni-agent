import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr, mean_ptr, out_ptr,
    M, n_elem,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * M
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, M, BLOCK):
        mask = (start + offs) < M
        acc += tl.load(base + start + offs, mask=mask, other=0.0).to(tl.float32)
    val = tl.sum(acc) / M
    val = val + tl.load(mean_ptr)
    tl.store(out_ptr + row, val.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x4 = x.reshape(x.shape[0], -1)
        B, M = x4.shape
        out = torch.empty((B,), dtype=x4.dtype, device=x4.device)
        BLOCK = 1024
        _flatten_mean_kernel[(B,)](
            x4, self.mean, out,
            M, M,
            BLOCK=BLOCK,
        )
        return out
