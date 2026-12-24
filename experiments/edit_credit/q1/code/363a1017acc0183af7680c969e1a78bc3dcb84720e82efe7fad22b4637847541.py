import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_countnz_kernel(x_ptr, y_ptr, out_ptr,
                        B, M, K, N,
                        BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)

    bx = x_ptr + pid_b * M * K
    by = y_ptr + pid_b * K * N

    k_off = tl.arange(0, BLOCK_SIZE)
    n_off = tl.arange(0, BLOCK_SIZE)

    k_mask = k_off < K
    n_mask = n_off < N

    acc = tl.zeros((BLOCK_SIZE,), tl.float32)
    for n0 in tl.range(0, N, BLOCK_SIZE):
        ncol = n0 + n_off
        ytile = tl.load(by + k_off[:, None] * N + ncol[None, :],
                        mask=k_mask[:, None] & (n_mask[None, :]),
                        other=0.0)
        xtile = tl.load(bx + pid_m * K + k_off, mask=k_mask, other=0.0)
        acc += tl.sum(xtile[:, None] * ytile, 0)

    nonzero = (acc != 0.0).to(tl.int32)
    nz = tl.sum(nonzero, 0)
    tl.store(out_ptr + pid_b * M + pid_m, nz)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((B, M), device=x.device, dtype=torch.int32)
        BLOCK_SIZE = 16
        grid = (B, M)
        _bmm_countnz_kernel[grid](x, y, out, B, M, K, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2, 3, 4)
    y = torch.randn(2, 4, 5)
    dim = 2
    model = ModelNew([2, 3, 4], dim)
    out = model(x, y)
    ref = torch.count_nonzero(torch.bmm(x, y), dim=dim)
    print(out, ref.tolist())
