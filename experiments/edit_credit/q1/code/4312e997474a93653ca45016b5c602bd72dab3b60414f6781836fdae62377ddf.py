import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(
    x_ptr,
    ref_ptr,
    out_ptr,
    N,            # number of columns in x
    BLOCK_N: tl.constexpr,
    BLOCK_MREF: tl.constexpr,
):
    pid_m = tl.program_id(0)

    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    x_row = tl.load(x_ptr + pid_m * N + offs_n, mask=mask_n, other=0.0)
    x_row = tl.abs(x_row)

    offs_r = tl.arange(0, BLOCK_MREF)
    ref = tl.load(ref_ptr + offs_r)

    # x_row: (1, BLOCK_N), ref: (BLOCK_MREF, 1) -> broadcast compare to (BLOCK_MREF, BLOCK_N)
    cmp = x_row[None, :] == ref[:, None]
    any_hit = tl.max(cmp.to(tl.int1), axis=0)  # (BLOCK_N,)

    tl.store(out_ptr + pid_m * N + offs_n, any_hit, mask=mask_n)


def _next_pow2(v):
    p = 1
    while p < v:
        p *= 2
    return p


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
            N,
            BLOCK_N=_next_pow2(N),
            BLOCK_MREF=_next_pow2(M_ref),
        )
        return out.reshape(x.shape)


if __name__ == "__main__":
    torch.manual_seed(0)
    in_features = 128
    bias_shape = (in_features,)
    m = ModelNew(in_features, bias_shape)
    x = torch.randn(16, in_features)
    got = m(x)
    exp = torch.isin(torch.abs(x), m.isin_input)
    print("match", bool(torch.equal(got, exp)), "shape", tuple(got.shape), "dtype", got.dtype)
