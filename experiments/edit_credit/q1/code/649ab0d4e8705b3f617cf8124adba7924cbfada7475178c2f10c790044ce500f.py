import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_diag_kernel(X, OUT, N2, S2, S3, BLOCK_SIZE: tl.constexpr):
    # x is 4-D (1, 1, N2, N3). torch.squeeze drops the two size-1 leading dims,
    # yielding a 2-D (N2, N3) tensor whose diagonal element k is at flat offset
    # k*S2 + k*S3 (the size-1 leading dims contribute 0). We gather that diagonal.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N2
    addr = offs * (S2 + S3)
    x = tl.load(X + addr, mask=mask)
    tl.store(OUT + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = list(x.shape)
        out = torch.empty(shape[2], dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 16
        grid = (triton.cdiv(shape[2], BLOCK_SIZE),)
        _squeeze_diag_kernel[grid](
            x, out, shape[2], x.stride(2), x.stride(3),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
