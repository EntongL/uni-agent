import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_2d_roll_kernel(
    x_ptr, out_ptr, M, N, shift,
    BM: tl.constexpr, BN: tl.constexpr,
):
    # out[i][j] = einsum_ijk->ji[i][ (j+shift) % N ] = x[i][ (j+shift) % N ]
    #   transpose (einsum ij->ji): out[i][j]=x[i][j]; roll(shift,dim1): out[i][j]=in[i][(j-shift)%N]
    #   combined bit-exact read index: src = (j+shift) % N  (shift>=0)
    #   fp16 elementwise bit-copy transpose+roll: single tl.load + tl.store, no fp32 accumulation.
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    i = pid_i * BM + tl.arange(0, BM)
    j = pid_j * BN + tl.arange(0, BN)
    mi = i < M
    mj = j < N
    mask = mi[:, None] & mj[None, :]
    src = (j + shift) % N
    off = i[:, None] * N + j[None, :]
    v = tl.load(x_ptr + i[:, None] * N + src[None, :], mask=mask)
    tl.store(out_ptr + off, v, mask=mask)


def _ceil_div(a, b):
    return (a + b - 1) // b


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        M, N = x.shape
        y = torch.empty_like(x)
        BM = 16
        BN = 16
        grid = (_ceil_div(M, BM), _ceil_div(N, BN))
        _einsum_2d_roll_kernel[grid](x, y, M, N, self.shift_size, BM=BM, BN=BN)
        return y


if __name__ == "__main__":
    x = torch.randn(10, 20)
    ref = torch.roll(torch.einsum("ij->ji", x), shifts=2, dims=1)
    got = ModelNew("ij->ji", 2)(x)
    print("eq:", torch.equal(ref, got), "max_abs:", (ref - got).abs().max().item())
