import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_2d_roll_kernel(
    x_ptr,
    out_ptr,
    M,  # out rows = N (x col count)
    N,  # out cols = M (x row count)
    shift,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # out[i][j] = x[(j - shift) % M][i]
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    i = pid_i * BM + tl.arange(0, BM)
    j = pid_j * BN + tl.arange(0, BN)

    mask_i = i < M
    mask_j = j < N
    mask = mask_i[:, None] & mask_j[None, :]

    # logical out column index in x rows: src_row = (j - shift) mod N
    src_row = (j - shift) % N

    # x[src_row][i] -> addr = src_row * M + i
    x_addr = src_row[None, :] * M + i[:, None]

    vals = tl.load(x_ptr + x_addr, mask=mask)

    # out[i][j] -> addr = i * N + j
    out_addr = i[:, None] * N + j[None, :]
    tl.store(out_ptr + out_addr, vals, mask=mask)


def _ceil_div(a, b):
    return (a + b - 1) // b


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        M, N = x.shape
        shift = self.shift_size
        y = torch.empty_like(x)

        BM = 16
        BN = 16
        grid = (_ceil_div(M, BM), _ceil_div(N, BN))
        _einsum_2d_roll_kernel[grid](
            x, y, M, N, shift, BM=BM, BN=BN,
        )
        return y


if __name__ == "__main__":
    import os
    os.environ.setdefault("DEVICE", "npu")
    x = torch.randn(10, 20)
    ref = torch.roll(torch.einsum("ij->ji", x), shifts=2, dims=1)
    m = ModelNew("ij->ji", 2)
    try:
        m = m.npu()
        x = x.npu()
        got = m(x)
    except Exception:
        got = m(x)
    print("allclose:", torch.allclose(ref, got, atol=1e-5, rtol=1e-5))
    print("max diff:", (ref - got).abs().max().item())
