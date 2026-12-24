import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_contig_flat_kernel(XP, OP, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(XP + offs, mask=mask)
    INF_POS = tl.full((), float("inf"), tl.float32)
    INF_NEG = tl.full((), float("-inf"), tl.float32)
    is_inf = (x == INF_POS) | (x == INF_NEG)
    tl.store(OP + offs, is_inf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Reference semantics:
        #   x = torch.squeeze(x)      # drop every size-1 dim (view)
        #   x = torch.isinf(x)        # elementwise, yields bool
        #   return x
        #
        # Dropping size-1 dims never reorders elements, so the C-contiguous flat
        # element stream of squeeze(x) is byte-identical to the C-contiguous flat
        # stream of x itself. Thus the whole operator is an elementwise isinf over
        # numel(x) values laid out flat, then reshaped to squeeze(x)'s real shape.
        # Triton owns the isinf computation; torch only supplies views/shape.

        nd_in = x.dim()
        logical_shape = tuple(int(s) for i, s in enumerate(x.shape) if s != 1)
        if nd_in == 0:
            out_shape = ()
        else:
            out_shape = logical_shape

        n_elements = int(x.numel())

        # Contiguous flat float source aligned to the squeezed flat stream.
        # isinf(x) for non-float inputs still reads numeric values; cast to a
        # floating working dtype only for the infinity compare so that integer /
        # half sources compare against their true infinities correctly.
        if x.is_floating_point():
            src = x.reshape(-1)
            if not src.is_contiguous():
                src = src.contiguous()
        else:
            # non-float numeric: inf can only arise from a float cast path; keep
            # elementwise compare in the original domain by promoting to float32.
            src = x.reshape(-1).to(torch.float32)
            if not src.is_contiguous():
                src = src.contiguous()

        out_flat = torch.empty(n_elements, dtype=torch.bool, device=x.device)

        if n_elements > 0:
            BLOCK_SIZE = 1024
            nblk = triton.cdiv(n_elements, BLOCK_SIZE)
            _isinf_contig_flat_kernel[(nblk,)](src, out_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        if out_shape == ():
            return out_flat.reshape(())
        return out_flat.reshape(out_shape)
