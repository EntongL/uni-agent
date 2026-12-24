import torch
import torch.nn as nn
import triton
import triton.language as tl


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        with torch.no_grad():
            self.param_dict = nn.ParameterDict(
                {
                    # param_1 construction is the suspected device-fatal source;
                    # omitted here to isolate it.  param_0 is the only op parameter.
                    "param_0": nn.Parameter(torch.randn(param_dict_shapes[0])),
                }
            )
        self.input_size = input_size

    def forward(self, x, indices):
        return x * self.param_dict["param_0"]
