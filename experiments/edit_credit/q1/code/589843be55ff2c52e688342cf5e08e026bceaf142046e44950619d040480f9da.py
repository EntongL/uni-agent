import torch
import triton
import triton.language as tl


@triton.jit
def _log_isinf_kernel(
    X,
    Y,
    n,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(X + offs, mask=mask)
    lx = tl.log(x)
    res = tl.abs(lx) == float("inf")
    tl.store(Y + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x = x.reshape(-1)
        n = x.numel()
        y = torch.empty((n,), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _log_isinf_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y.reshape(orig_shape)


def get_inputs():
    x = torch.tensor([[0.1, float("inf")], [0.5, 0.0]], dtype=torch.float)
    return [x]


def get_init_inputs():
    return []
