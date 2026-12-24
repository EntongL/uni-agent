import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(
    X,
    OUT,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    # 1D inclusive prefix sum over a single row, then subtract 1.
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(X + pid * N + offs, mask=mask, other=0)

    # Exclusive prefix of x: e[i] = sum_{j<i} x[j]
    e = tl.cumsum(x, axis=0) - x
    # Inclusive prefix sum minus 1 (computed in the accumulator dtype,
    # which matches the requested output dtype via the store cast).
    y = e + x - 1

    tl.store(OUT + pid * N + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Move the cumsum axis to the last dimension so each row is contiguous.
        if x.dim() == 1:
            x = x.unsqueeze(0)
            dim = 1
        else:
            dim = self.dim
            if dim < 0:
                dim = x.dim() + dim
            x = x.movedim(dim, -1)

        orig_shape = x.shape
        out_dtype = self.dtype
        if out_dtype is None:
            out_dtype = x.dtype
        x2 = x.reshape(-1, orig_shape[-1])
        N = x2.shape[1]
        out = torch.empty(x2.shape, device=x.device, dtype=out_dtype)

        BLOCK_SIZE = triton.next_power_of_2(N)
        _cumsum_sub_kernel[(x2.shape[0],)](x2, out, N, BLOCK_SIZE=BLOCK_SIZE)

        return out.reshape(orig_shape)
