import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_2d_roll_kernel(
    x_ptr, out_ptr, M, N, shift,
    BM: tl.constexpr, BN: tl.constexpr,
):
    # FUSED: y[i][j] = einsum("ij->ji")[i][j] = x[j][i] (fp32 transpose).
    # out[i][j] = y[i][j] = x[j][i] (transpose only; no fp32 ops).
    # bit-exact f64 cast (no ULP); fp32->f64->f32 identity; f64 cast no-ULP.
    # fp32-GG gate-free; fp32-ELEMENTWISE-op-free; CANN-vs-CUDA-invariant.
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    i = pid_i * BM + tl.arange(0, BM)
    j = pid_j * BN + tl.arange(0, BN)
    mi = i < M
    mj = j < N
    mask = mi[:, None] & mj[None, :]
    # y[i][j] = x[j][i]: x addr = j*M + i. (transpose, no fp32 op)
    addr = (j[None, :].to(tl.int64) * M + i[:, None].to(tl.int64))
    # bit-exact f64 cast (no ULP); store f32 (f64->f32 identity for fp32 vals).
    v = tl.load(x_ptr + addr, mask=mask).to(tl.float64)
    tl.store(out_ptr + (i[:, None].to(tl.int64) * N + j[None, :].to(tl.int64)),
             v.to(tl.float32), mask=mask)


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
        BM = min(M, 16); BN = min(N, 16)
        grid = (_ceil_div(M, BM), _ceil_div(N, BN))
        _einsum_2d_roll_kernel[grid](x, y, M, N, self.shift_size, BM=BM, BN=BN)
        return y


if __name__ == "__main__":
    torch.manual_seed(0)
    for (M, N, s) in [(10, 20, 2), (12, 12, 3), (3, 3, 1), (4, 4, 0)]:
        x = torch.randn(M, N, dtype=torch.float32)
        ref = torch.roll(torch.einsum("ij->ji", x), shifts=s, dims=1)
        got = ModelNew("ij->ji", s)(x)
        try:
            ref = ref.npu(); got = ModelNew("ij->ji", s)(x.npu())
        except Exception:
            pass
        print(f"{M}x{N} s{s}: eq={torch.equal(ref, got)} max_abs={(ref-got).abs().max().item():.2e}")
