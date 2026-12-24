import torch
import triton
import triton.language as tl


@triton.jit
def _triu_roll_kernel(x_ptr, out_ptr, M, N, stride_shift, diagonal):
    # x: (M, N) contiguous. Output y[i,j] = roll(triu(x), shift, dim=1)
    # y[i,j] = triu(x)[i, (j - shift) % N]
    pid = tl.program_id(0)
    row = pid // N
    col = pid % N

    src_col = (col - stride_shift) % N
    # triu(x, diagonal): keep x[row, src_col] if src_col - row >= diagonal else 0
    keep = (src_col - row) >= diagonal

    offs = row * N + src_col
    val = tl.load(x_ptr + offs)
    out = tl.where(keep, val, 0.0)
    tl.store(out_ptr + pid, out)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, stride, diagonal):
        super().__init__()
        self.stride = stride
        self.diagonal = diagonal

    def forward(self, x):
        x = x.contiguous()
        flat = x.reshape(-1)
        N = flat.numel()
        out = torch.empty_like(flat)
        grid = (N,)
        _triu_roll_kernel[grid](
            flat, out, 1, N, self.stride, self.diagonal,
            num_warps=1,
        )
        return out.reshape(x.shape)
