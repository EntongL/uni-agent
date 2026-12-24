import torch
import triton
import triton.language as tl


# Sort one line (length N) ascending with tl.sort on a register-resident vector.
# X/Y are row-major (lines, N) contiguous; program `line` handles row `line`.
# Padded lanes (cols >= N) load as +inf so they sort to the tail and are masked on store.
# BLOCK_N is a power of two >= N, passed as constexpr.
@triton.jit
def _line_sort_kernel(X, Y, N, BLOCK_N: tl.constexpr):
    line = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    ptrs = X + line * N + cols
    vals = tl.load(ptrs, mask=mask, other=float("inf"))
    sorted_vals = tl.sort(vals, descending=False)
    out_ptrs = Y + line * N + cols
    tl.store(out_ptrs, sorted_vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, weight_shape):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # reference: argsort(x, dim) then gather == x sorted ascending along dim.
        x = x.contiguous()
        nd = x.dim()
        dim = self.dim % nd
        N = x.shape[dim]

        # permute so the sorted dim is LAST, giving a contiguous row-major (lines, N).
        lead = [d for d in range(nd) if d != dim]
        order = lead + [dim]                 # sorted dim -> last
        x_perm = x.permute(order)            # (*lead_shape, N)
        lead_shape = tuple(x.shape[d] for d in lead)
        x_2d = x_perm.reshape(-1, N).contiguous()   # (lines, N) row-major
        lines = x_2d.shape[0]

        y_2d = torch.empty_like(x_2d)

        # power-of-two block size, single expression (no host loop)
        BLOCK_N = 1 << (N - 1).bit_length()

        _line_sort_kernel[(lines,)](x_2d, y_2d, N, BLOCK_N=BLOCK_N)

        # fold back: (lines, N) -> (*lead_shape, N) -> permute inverse -> original shape
        y_perm = y_2d.reshape(lead_shape + (N,))
        inv = [0] * nd
        for new_pos, orig in enumerate(order):
            inv[orig] = new_pos
        y_out = y_perm.permute(inv).reshape(x.shape)
        return y_out.contiguous()


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1, (64, 128)]
