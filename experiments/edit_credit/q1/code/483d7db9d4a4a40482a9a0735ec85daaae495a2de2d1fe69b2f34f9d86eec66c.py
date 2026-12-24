import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_diag_kernel(
    x_ptr,
    out_ptr,
    half_n,  # 64
    N: tl.constexpr,  # 64 (power-of-2 block)
):
    # Single program handles the whole small vector.
    # x is shape (1, 2*half_n) contiguous. x_ptr points to x[0].
    offs = tl.arange(0, N)
    # Load first half and second half of the row
    a = tl.load(x_ptr + offs)            # x[0, 0:half_n]
    b = tl.load(x_ptr + half_n + offs)   # x[0, half_n:2*half_n]
    # GLU: a * sigmoid(b)
    sig_b = tl.sigmoid(b)
    d = a * sig_b  # diagonal values, shape (N,)

    # Build diagonal matrix out[i,j] = d[i] if i==j else 0
    # out shape (half_n, half_n) = (N, N)
    # We store tile by tile. Since N is small (64), do it in one go with 2D indexing.
    row = tl.arange(0, N)[:, None]  # (N, 1)
    col = tl.arange(0, N)[None, :]  # (1, N)
    # diag_val: out[i,i] = d[i]; we need to broadcast d along columns where row==col
    # mask_diag[i,j] = (row==col)
    mask_diag = (row == col)  # (N, N)
    # d_bcast[i,j] = d[i] broadcast across columns
    d_bcast = d[:, None]  # (N, 1) -> broadcast to (N, N)
    vals = tl.where(mask_diag, d_bcast, tl.zeros((N, N), dtype=d.dtype))
    # Store to out_ptr at offset row*N + col
    out_offs = row * N + col  # (N, N)
    tl.store(out_ptr + out_offs, vals)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim):
        super().__init__()
        self.input_size = input_size
        self.dim = dim

    def forward(self, x):
        # x shape: (1, input_size) where input_size = 128
        # half_n = input_size // 2 = 64
        half_n = self.input_size // 2
        # Make sure x is contiguous and on the right device
        x_contig = x.contiguous()
        out = torch.empty((half_n, half_n), dtype=x_contig.dtype, device=x_contig.device)
        # Round half_n up to next power of 2 for Triton arange
        N = triton.next_power_of_2(half_n)
        # We need to handle the case where half_n may not be power of 2.
        # For this episode half_n=64 which is power of 2.
        # But to be safe, if half_n != N, we need masking. Let's handle general case.
        if half_n == N:
            _glu_diag_kernel[(1,)](x_contig, out, half_n, N=N)
        else:
            # Fallback: use a masked kernel
            _glu_diag_masked_kernel[(1,)](x_contig, out, half_n, HN=half_n, N=N)
        return out


@triton.jit
def _glu_diag_masked_kernel(
    x_ptr,
    out_ptr,
    half_n,
    HN: tl.constexpr,  # actual half_n
    N: tl.constexpr,   # next power of 2
):
    offs = tl.arange(0, N)
    mask = offs < half_n
    a = tl.load(x_ptr + offs, mask=mask, other=0.0)
    b = tl.load(x_ptr + half_n + offs, mask=mask, other=0.0)
    sig_b = tl.sigmoid(b)
    d = a * sig_b  # (N,)

    row = tl.arange(0, N)[:, None]
    col = tl.arange(0, N)[None, :]
    mask_diag = (row == col) & (row < half_n) & (col < half_n)
    d_bcast = d[:, None]
    vals = tl.where(mask_diag, d_bcast, tl.zeros((N, N), dtype=d.dtype))
    # out is (half_n, half_n), so we need to index into it correctly
    # Only store where both row and col < half_n
    store_mask = (row < half_n) & (col < half_n)
    out_offs = row * half_n + col
    tl.store(out_ptr + out_offs, vals, mask=store_mask)
