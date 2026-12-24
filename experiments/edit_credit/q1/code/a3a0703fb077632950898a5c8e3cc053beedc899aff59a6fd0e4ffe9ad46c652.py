import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_or_transpose_kernel(
    X_ptr, O_ptr,
    n_rows, n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    # x = relu(x)   -> non-negative
    # out[i,j] = (x[i,j] > 0) | (x[j,i] > 0)   (logical_or of bools)
    # x is float, non-square possible, symmetric-square math over min(n_rows,n_cols)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_rows * n_cols
    i = offs // n_cols
    j = offs % n_cols

    m0 = (offs < n_rows * n_cols) & (i < n_cols)
    m1 = (offs < n_rows * n_cols) & (j < n_rows)

    xi = tl.load(X_ptr + i * n_cols + j, mask=m0, other=0.0)
    xj = tl.load(X_ptr + j * n_cols + i, mask=m1, other=0.0)

    # relu then logical_or; relu non-negative so >0 == !=0 == (x>0)
    v0 = xi > 0.0
    v1 = xj > 0.0
    res = (v0 | v1)

    tl.store(O_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        out = torch.empty((n_rows, n_cols), dtype=torch.bool, device=x.device)
        x2 = x.contiguous()
        total = n_rows * n_cols
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _relu_or_transpose_kernel[grid](
            x2, out, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE
        )
        return out


if __name__ == "__main__":
    import reference as ref
    m = ref.Model(*ref.get_init_inputs())
    inp = ref.get_inputs()
    expected = m(*inp)
    mine = ModelNew(*ref.get_init_inputs())
    got = mine(*inp)
    assert got.shape == expected.shape, (got.shape, expected.shape)
    assert got.dtype == expected.dtype, (got.dtype, expected.dtype)
    print("match:", torch.equal(got, expected), "shape", tuple(got.shape), got.dtype)
