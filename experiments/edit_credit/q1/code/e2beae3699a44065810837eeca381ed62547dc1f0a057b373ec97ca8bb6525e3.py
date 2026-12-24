import torch
import triton
import triton.language as tl


@triton.jit
def _log_isnan_1d_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    GRID_PROGRAMS: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # log(x) is NaN iff x is NaN or x < 0 (matches torch.log float32 semantics;
    # log(0) == -inf which is not NaN). Compute via tl.log then test isnan for
    # fidelity, OR with the analytic condition to be robust across backends.
    lx = tl.log(x)
    nan_via_log = lx != lx
    analytic = (x != x) | (x < 0)
    res = (nan_via_log | analytic).to(tl.int8)
    tl.store(out_ptr + offs, res, mask=mask)


@triton.jit
def _log_isnan_2d_kernel(
    x_ptr,
    out_ptr,
    R,
    C,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = (offs_r[:, None] < R) & (offs_c[None, :] < C)
    base = x_ptr + offs_r[:, None] * C + offs_c[None, :]
    x = tl.load(base, mask=mask)
    lx = tl.log(x)
    nan_via_log = lx != lx
    analytic = (x != x) | (x < 0)
    res = (nan_via_log | analytic).to(tl.int8)
    tl.store(out_ptr + offs_r[:, None] * C + offs_c[None, :], res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.input_channels = input_channels

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        if x.dim() == 2:
            R, C = x.shape
            BLOCK_R = 16
            BLOCK_C = 64
            grid = (triton.cdiv(R, BLOCK_R), triton.cdiv(C, BLOCK_C))
            _log_isnan_2d_kernel[grid](x, out, R, C, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        else:
            flat = x.reshape(-1)
            n = flat.numel()
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(n, BLOCK_SIZE),)
            _log_isnan_1d_kernel[grid](flat, out, n, BLOCK_SIZE=BLOCK_SIZE, GRID_PROGRAMS=grid[0])
        return out


def get_inputs():
    x = torch.tensor([[1.2, 2.3, float("nan")], [3.4, float("nan"), 5.6]], dtype=torch.float32)
    return [x]


def get_init_inputs():
    return [get_inputs()[0].shape[1]]
