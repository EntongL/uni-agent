import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(
    x_ptr,
    ref_ptr,
    out_ptr,
    M,          # number of rows in x
    N,          # number of columns in x
    M_ref,      # number of reference values
    BLOCK_N: tl.constexpr,
    BLOCK_MREF: tl.constexpr,
):
    pid_m = tl.program_id(0)
    if pid_m >= M:
        return

    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    x_row = tl.load(x_ptr + pid_m * N + offs_n, mask=mask_n, other=0.0)
    x_row = tl.abs(x_row)

    any_hit = tl.zeros((BLOCK_N,), dtype=tl.int1)
    for r0 in tl.range(0, M_ref, BLOCK_MREF):
        offs_r = r0 + tl.arange(0, BLOCK_MREF)
        mask_r = offs_r < M_ref
        ref = tl.load(ref_ptr + offs_r, mask=mask_r, other=float("inf"))
        ref2d = ref[None, :]
        cmp = x_row[:, None] == ref2d[None, :]
        cmp = cmp & mask_r[None, :]
        any_hit = any_hit | tl.max(cmp.to(tl.int1), axis=1)

    tl.store(out_ptr + pid_m * N + offs_n, any_hit, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.isin_input = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x2 = x.reshape(-1, x.shape[-1])
        M = x2.shape[0]
        N = x2.shape[1]
        M_ref = self.isin_input.numel()

        out = torch.empty((M, N), dtype=torch.bool, device=x.device)
        grid = (M,)
        _abs_isin_kernel[grid](
            x2,
            self.isin_input.reshape(-1),
            out,
            M,
            N,
            M_ref,
            BLOCK_N=N,
            BLOCK_MREF=32,
        )
        return out.reshape(x.shape)


if __name__ == "__main__":
    torch.manual_seed(0)
    in_features = 128
    bias_shape = (in_features,)
    ref = Model(in_features, bias_shape) if "Model" in globals() else None
    m = ModelNew(in_features, bias_shape)
    x = torch.randn(16, in_features)
    got = m(x)
    exp = torch.isin(torch.abs(x), m.isin_input)
    print("match", bool(torch.equal(got, exp)), "shape", tuple(got.shape), "dtype", got.dtype)
