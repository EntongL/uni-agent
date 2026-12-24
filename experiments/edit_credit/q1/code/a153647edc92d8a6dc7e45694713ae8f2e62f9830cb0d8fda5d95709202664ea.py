import torch
import triton
import triton.language as tl


@triton.jit
def _log_flip_kernel(
    x_ptr,
    out_ptr,
    n_rows,
    n_cols,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = n_rows - 1 - (pid // n_cols)
    col = n_cols - 1 - (pid % n_cols)
    x_val = tl.load(x_ptr + row * n_cols + col)
    tl.store(out_ptr + pid, tl.log(x_val))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        total = n_rows * n_cols
        _log_flip_kernel[(total,)](
            x,
            out,
            n_rows,
            n_cols,
            BLOCK=1,
        )
        return out
