import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_repeat_interleave_kernel(
    numerator_ptr,
    output_ptr,
    numerator_rows,
    numerator_cols,
    repeats,
    dimension,
    denominator,
    BLOCK: tl.constexpr,
):
    # numerator shape: (numerator_rows, numerator_cols)
    # output shape depends on dimension:
    #   dimension == 0: (numerator_rows * repeats, numerator_cols)
    #   dimension == 1: (numerator_rows, numerator_cols * repeats)
    pid = tl.program_id(0)

    if dimension == 0:
        # output row = out_row // repeats, col = out_col
        out_row = pid // numerator_cols
        out_col = pid % numerator_cols
        src_row = out_row // repeats
        val = tl.load(numerator_ptr + src_row * numerator_cols + out_col)
        result = tl.fmod(val, denominator)
        tl.store(output_ptr + out_row * numerator_cols + out_col, result)
    else:
        # output row = out_row, col = out_col // repeats
        out_row = pid // (numerator_cols * repeats)
        out_col = pid % (numerator_cols * repeats)
        src_col = out_col // repeats
        val = tl.load(numerator_ptr + out_row * numerator_cols + src_col)
        result = tl.fmod(val, denominator)
        tl.store(output_ptr + out_row * (numerator_cols * repeats) + out_col, result)


class ModelNew(torch.nn.Module):
    def __init__(self, numerator_shape, denominator, repeats, dimension):
        super(ModelNew, self).__init__()
        self.numerator = torch.nn.Parameter(torch.randn(*numerator_shape))
        self.denominator = denominator
        self.repeats = repeats
        self.dimension = dimension

    def forward(self, x):
        numerator = self.numerator
        numerator_rows, numerator_cols = numerator.shape
        repeats = self.repeats
        dimension = self.dimension
        denominator = self.denominator

        if dimension == 0:
            out_rows = numerator_rows * repeats
            out_cols = numerator_cols
        else:
            out_rows = numerator_rows
            out_cols = numerator_cols * repeats

        output = torch.empty((out_rows, out_cols), device=numerator.device, dtype=numerator.dtype)
        total = out_rows * out_cols
        grid = (total,)
        _fmod_repeat_interleave_kernel[grid](
            numerator,
            output,
            numerator_rows,
            numerator_cols,
            repeats,
            dimension,
            denominator,
            BLOCK=1,
        )
        return output
