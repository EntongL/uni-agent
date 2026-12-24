import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X, Out, M, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    x = tl.load(X + row * M + row, mask=mask)
    isneg = (x == float("-inf")).to(tl.int8)
    tl.store(Out + row, isneg, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=torch.int8, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(M)
        _isneginf_diag_kernel[(M,)](x, out, M, BLOCK_SIZE=BLOCK_SIZE)
        return out


if __name__ == "__main__":
    import torch

    shape = (64, 128)
    x = torch.randn(shape)
    ref = torch.diag(torch.isneginf(x))
    model = ModelNew(shape)
    out = model(x)
    print("ref dtype:", ref.dtype, "out dtype:", out.dtype)
    print("ref:", ref[:8])
    print("out:", out[:8])
    print("allclose:", torch.equal(ref.to(torch.int8), out))
