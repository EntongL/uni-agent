import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(x_ptr, y_ptr, values_ptr, out_ptr,
                          M, N, V,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M * N

    row = offs // N
    x = tl.load(x_ptr + row, mask=mask, other=0)

    # Load values in blocks and accumulate membership.
    found = tl.zeros((BLOCK_SIZE,), dtype=tl.int1)
    vstart = 0
    while vstart < V:
        voff = vstart + tl.arange(0, BLOCK_SIZE)
        vmask = voff < V
        v = tl.load(values_ptr + voff, mask=vmask, other=0)
        # element-wise comparison x[:, None] == v[None, :]
        cmp = (x[:, None] == v[None, :]) & vmask[None, :]
        found = found | tl.max(cmp.to(tl.int1), axis=1)
        vstart += BLOCK_SIZE

    out = found.to(tl.int8)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        N = y.shape[0]
        V = values.shape[0]
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)
        total = M * N
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _meshgrid_isin_kernel[grid](x, y, values, out, M, N, V, BLOCK_SIZE=BLOCK_SIZE)
        return out
