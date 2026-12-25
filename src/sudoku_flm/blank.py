"""Keep every given digit and separator fixed throughout the FLM trajectory."""

import torch
from .board import Layout


def blank_mask(prefix):
    if prefix.ndim != 2 or prefix.shape[1] != Layout.prompt_len:
        raise ValueError("Expected the 91-token Sudoku prefix")
    return torch.cat(
        (torch.zeros_like(prefix, dtype=torch.bool), prefix[:, 1:90] == 0), dim=1
    )


class BlankSampler:
    def __init__(self, euler):
        self.euler = euler

    def init_state(self, model, num_samples, **kwargs):
        prefix = kwargs["prefix_tokens"]
        active = blank_mask(prefix)
        state = self.euler.init_state(model, num_samples, **kwargs)
        state.active = active
        state.fixed = torch.cat((prefix, prefix[:, 1:90]), dim=1)
        state.clean = torch.cat(
            (state.prefix_tokens, state.prefix_tokens[:, 1:90]), dim=1
        )
        return self.project(state)

    @staticmethod
    def project(state):
        if state.done:
            state.xt = torch.where(state.active, state.xt, state.fixed)
        else:
            state.xt = torch.where(state.active.unsqueeze(-1), state.xt, state.clean)
        return state

    def step(self, model, state):
        return self.project(self.euler.step(model, state))

    def metadata(self, state):
        return self.euler.metadata(state)
