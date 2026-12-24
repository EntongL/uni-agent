import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_diag_kernel(X_ptr, OUT_ptr, HALF: tl.constexpr, N_DIAG: tl.constexpr):
    """
    X has shape (1, 2*HALF). GLU(dim=1) splits into left=X[:, :HALF], right=X[:, HALF:].
    glu_out[i] = left[i] * sigmoid(right[i])  for i in [0, HALF)
    Output is a (HALF x HALF) diagonal matrix with glu_out on the diagonal.
    """
    pid = tl.program_id(0)
    # Each program handles one diagonal element
    # Load left and right values
    left_val = tl.load(X_ptr + pid)
    right_val = tl.load(X_ptr + HALF + pid)
    sig = tl.sigmoid(right_val)
    val = left_val * sig
    # Store to diagonal position (pid, pid) in OUT (HALF x HALF)
    out_ptr = OUT_ptr + pid * N_DIAG + pid
    tl.store(out_ptr, val)


@triton.jit
def _glu_diag_full_kernel(X_ptr, OUT_ptr, HALF: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    """
    Full diagonal matrix kernel.
    X has shape (1, 2*HALF).
    Output is (HALF x HALF) matrix where OUT[i,j] = glu_out[i] if i==j else 0.
    Grid: (HALF * HALF / BLOCK_SIZE^2,) or we use 2D grid.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # For each (m, n) position, value is glu_out[m] if m==n else 0
    mask_m = offs_m < HALF
    mask_n = offs_n < HALF
    mask_2d = mask_m[:, None] & mask_n[None, :]

    # Load glu_out[m] for each row m
    left_val = tl.load(X_ptr + offs_m, mask=mask_m, other=0.0)
    right_val = tl.load(X_ptr + HALF + offs_m, mask=mask_m, other=0.0)
    sig = tl.sigmoid(right_val)
    glu_vals = left_val * sig  # shape (BLOCK_SIZE,)

    # Build output tile: OUT[m,n] = glu_vals[m] if m==n else 0
    # diagonal mask: offs_m == offs_n
    diag_mask = (offs_m[:, None] == offs_n[None, :]) & mask_2d
    # broadcast glu_vals along columns, zero out non-diagonal
    vals = tl.where(diag_mask, glu_vals[:, None], tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=X_ptr.dtype.element_ty))
    out_ptrs = OUT_ptr + offs_m[:, None] * HALF + offs_n[None, :]
    tl.store(out_ptrs, vals, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.half = input_size // 2

    def forward(self, x):
        # x shape: (1, input_size) = (1, 128)
        # GLU(dim=1): split along last dim, output shape (1, 64)
        # torch.diag(x[0]): x[0] is (64,), diag makes (64, 64) diagonal matrix
        HALF = self.half  # 64
        out_shape = (HALF, HALF)
        out = torch.zeros(out_shape, device=x.device, dtype=x.dtype)

        # Use the full 2D kernel
        BLOCK_SIZE = 64
        grid = (triton.cdiv(HALF, BLOCK_SIZE), triton.cdiv(HALF, BLOCK_SIZE))
        _glu_diag_full_kernel[grid](x, out, HALF=HALF, BLOCK_SIZE=BLOCK_SIZE)

        return out
