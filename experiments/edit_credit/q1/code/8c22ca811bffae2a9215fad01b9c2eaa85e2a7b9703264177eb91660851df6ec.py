import torch
import triton
import triton.language as tl


@triton.jit
def _log_isinf_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.log(x)
    yu = y.to(tl.uint32, bitcast=True)
    inf_mask = (yu & 0x7FFFFFFF) == 0x7F800000
    tl.store(out_ptr + offs, inf_mask, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.bool)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log_isinf_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.tensor([[0.1, float("inf")], [0.5, 0.0]], dtype=torch.float)
    return [x]


def get_init_inputs():
    return []
