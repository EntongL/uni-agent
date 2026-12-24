import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_abs_kernel(x1, x2, out,
                     batch_size, num_matrices, matrix_size,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < num_matrices
    mask_n = offs_n < num_matrices

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, matrix_size):
        # x1[b, m, k] for all m
        a = tl.load(x1 + (b * num_matrices + offs_m) * matrix_size + k,
                    mask=mask_m, other=0.0)
        # x2[b, k, n] for all n
        bmat = tl.load(x2 + (b * matrix_size + k) * num_matrices + offs_n,
                       mask=mask_n, other=0.0)
        acc += a[:, None] * bmat[None, :]

    acc = tl.abs(acc)
    out_ptr = out + (b * num_matrices + offs_m[:, None]) * num_matrices + offs_n[None, :]
    tl.store(out_ptr, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, batch_size, num_matrices, matrix_size):
        super(ModelNew, self).__init__()
        self.batch_size = batch_size
        self.num_matrices = num_matrices
        self.matrix_size = matrix_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        batch_size = x1.shape[0]
        num_matrices = x1.shape[1]
        matrix_size = x1.shape[2]
        out = torch.empty((batch_size, num_matrices, num_matrices),
                          device=x1.device, dtype=x1.dtype)
        BM = max(16, triton.next_power_of_2(num_matrices))
        BN = max(16, triton.next_power_of_2(num_matrices))
        BK = 1
        grid = (triton.cdiv(num_matrices, BM), triton.cdiv(num_matrices, BN), batch_size)
        _bmm_abs_kernel[grid](x1, x2, out,
                              batch_size, num_matrices, matrix_size,
                              BM=BM, BN=BN, BK=BK)
        return out
