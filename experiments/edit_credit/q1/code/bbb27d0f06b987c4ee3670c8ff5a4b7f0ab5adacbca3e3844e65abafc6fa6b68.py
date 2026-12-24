import torch
import triton
import triton.language as tl


@triton.jit
def _log_flip_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    # Each program handles a tile of the input. The output is the flip of
    # log(x) along both dims: out[m, n] = log(x[M-1-m, N-1-n]).
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    row = offs // N
    col = offs % N
    mask = offs < M * N
    # source coordinates in x (reverse along both dims)
    src_row = M - 1 - row
    src_col = N - 1 - col
    src_offs = src_row * N + src_col
    src_mask = mask & (src_offs >= 0) & (src_offs < M * N)
    x = tl.load(x_ptr + src_offs, mask=src_mask, other=1.0)
    val = tl.log(x)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        total = M * N
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _log_flip_kernel[grid](x, out, M, N, BLOCK=BLOCK)
        return out


if __name__ == "__main__":
    m = ModelNew()
    t = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    print(m(t))
