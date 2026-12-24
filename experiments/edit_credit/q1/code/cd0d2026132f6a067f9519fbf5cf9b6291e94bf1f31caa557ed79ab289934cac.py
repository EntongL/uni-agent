import torch
import triton
import triton.language as tl


@triton.jit
def _log_isinf_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # log(x) is infinite iff x == 0 (-> -inf) or x == +inf (-> +inf).
    # +inf is detected by comparison against the largest finite float32.
    is_pos_inf = x >= 3.4028234663852886e38
    res = (x == 0.0) | is_pos_inf
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        n = x_flat.numel()
        out = torch.empty_like(x_flat, dtype=torch.bool)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _log_isinf_kernel[grid](x_flat, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
