import torch
import triton
import triton.language as tl


@triton.jit
def _eq_isinf_kernel(X, Y, EQ_OUT, INF_OUT, total_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offset < total_elements
    x = tl.load(X + block_offset, mask=block_mask)
    y = tl.load(Y + block_offset, mask=block_mask)
    # torch.eq semantics: IEEE ==; NaN != NaN is False
    eq = (x == y)
    # torch.isinf: |x| == inf
    isinf = (tl.abs(x) == float("inf"))
    tl.store(EQ_OUT + block_offset, eq, mask=block_mask)
    tl.store(INF_OUT + block_offset, isinf, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        total_elements = x.numel()
        equal = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        is_inf = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        BLOCK_SIZE = 128
        num_programs = triton.cdiv(total_elements, BLOCK_SIZE)
        _eq_isinf_kernel[(num_programs,)](x, y, equal, is_inf, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return equal, is_inf
