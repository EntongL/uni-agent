import torch
import triton
import triton.language as tl


@triton.jit
def _three_way_max_kernel(A_P, B_P, C_P, O_P, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    a = tl.load(A_P + offsets, mask=mask)
    b = tl.load(B_P + offsets, mask=mask)
    c = tl.load(C_P + offsets, mask=mask)
    cur = tl.maximum(a, b)
    res = tl.maximum(cur, c)
    tl.store(O_P + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape_x, shape_y):
        super().__init__()
        self.x = torch.nn.Parameter(torch.randn(shape_x))
        self.y = torch.nn.Parameter(torch.randn(shape_y))

    def forward(self, x, y):
        # reference: torch.maximum(torch.maximum(x, self.x), y)
        # three operands: forward x, param self.x, forward y
        a_in = x.contiguous()
        b_in = self.x.contiguous()
        c_in = y.contiguous()

        n_elements = a_in.numel()
        out = torch.empty_like(a_in)

        BLOCK_SIZE = 128
        total_blocks = triton.cdiv(n_elements, BLOCK_SIZE)
        _three_way_max_kernel[(total_blocks,)](
            a_in, b_in, c_in, out, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
