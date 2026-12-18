"""Peak CUDA memory of the training steps only, excluding evaluation work done inside fit."""
import torch


class TrainMemory:
    """Brackets the training work of each epoch with begin()/end(). Anything between an end()
    and the next begin() (validation, logging, checkpoints) does not count towards the training
    peak. Read-only: it reads and resets the allocator's peak counter, so no numerics change.

    Resetting the counter would cut short an outer measurement, so the overall peak seen inside
    fit is kept too (`finish` returns both, in MB; (None, None) without CUDA)."""

    def __init__(self, on: bool):
        self.on = on and torch.cuda.is_available()
        self.train = self.all = 0

    def begin(self):
        if self.on:
            self.all = max(self.all, torch.cuda.max_memory_allocated())
            torch.cuda.reset_peak_memory_stats()

    def end(self):
        if self.on:
            m = torch.cuda.max_memory_allocated()
            self.train, self.all = max(self.train, m), max(self.all, m)

    def finish(self):
        if not self.on:
            return None, None
        self.all = max(self.all, torch.cuda.max_memory_allocated())
        return round(self.train / 2**20, 1), round(self.all / 2**20, 1)
