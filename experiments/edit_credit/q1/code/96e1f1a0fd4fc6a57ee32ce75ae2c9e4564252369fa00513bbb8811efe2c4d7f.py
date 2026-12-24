import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_isinf_kernel(X, Out, TOTAL, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL
    # X is contiguous 4D (1,1,M,N) which is memory-equivalent to 2D (M,N)
    x = tl.load(X + offs, mask=mask)
    # isinf via bit manipulation on float32
    x_int = x.to(tl.int32, bitcast=True)
    mag_bits = x_int & 0x7FFFFFFF
    INF_BITS = 0x7F800000
    result = (mag_bits == INF_BITS)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute squeezed shape without calling torch.squeeze
        shape = list(x.shape)
        new_shape = [s for s in shape if s != 1]
        if len(new_shape) == 0:
            new_shape = [1]
        out = torch.empty(new_shape, dtype=torch.bool, device=x.device)
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _squeeze_isinf_kernel[grid](x, out, total, new_shape[0] if len(new_shape) > 0 else 1,
                                    new_shape[1] if len(new_shape) > 1 else 1, BLOCK_SIZE=BLOCK_SIZE)
        return out
