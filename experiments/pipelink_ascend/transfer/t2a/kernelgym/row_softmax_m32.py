import torch


class Model(torch.nn.Module):
    def forward(self, x):
        return torch.softmax(x.float(), dim=-1).half()


def get_inputs():
    return [torch.randn(32, 8192, dtype=torch.float16)]


def get_init_inputs():
    return []
