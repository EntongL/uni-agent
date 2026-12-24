import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X, Out, M):
    row = tl.program_id(0)
    x = tl.load(X + row * M + row)
    isneg = (x == float("-inf")).to(tl.int8)
    tl.store(Out + row, isneg)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=torch.int8, device=x.device)
        _isneginf_diag_kernel[(M,)](x, out, M)
        return out


if __name__ == "__main__":
    shape = (64, 128)
    x = torch.randn(shape)
    ref = torch.diag(torch.isneginf(x))
    model = ModelNew(shape)
    out = model(x)
    print("ref dtype:", ref.dtype, "out dtype:", out.dtype)
    print("ref:", ref[:8])
    print("out:", out[:8])
    print("allclose:", torch.equal(ref.to(torch.int8), out))
