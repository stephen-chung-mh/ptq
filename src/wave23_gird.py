import torch
from torch.nn import functional as F


def subsample_nonsink_indices(seq_len, m, *, device=None):
    """Select up to m evenly spaced token positions after the sink."""
    count = min(m, seq_len - 1)
    indices = torch.arange(max(0, count), device=device)
    return 1 + indices * (seq_len - 2) // max(1, count - 1)


def gram_mse_nonsink(student_hidden, teacher_hidden, indices):
    """Compare per-sequence cosine Gram matrices at the selected positions."""
    with torch.autocast(device_type=student_hidden.device.type, enabled=False):
        x = F.normalize(student_hidden[:, indices].float(), dim=-1, eps=1e-8)
        y = F.normalize(teacher_hidden[:, indices].float(), dim=-1, eps=1e-8)
        return (x @ x.mT - y @ y.mT).square().mean()


def linear_cka_nonsink(student_hidden, teacher_hidden, indices):
    """Compute one minus centered linear CKA over the selected batch tokens."""
    with torch.autocast(device_type=student_hidden.device.type, enabled=False):
        x = student_hidden[:, indices].flatten(0, 1).float()
        y = teacher_hidden[:, indices].flatten(0, 1).float()
        x = x - x.mean(dim=0)
        y = y - y.mean(dim=0)
        if x.size(0) < min(x.size(1), y.size(1)):
            xx, yy = x @ x.T, y @ y.T
            numerator = (xx * yy).sum()
        else:
            xx, yy = x.T @ x, y.T @ y
            numerator = (x.T @ y).square().sum()
        return 1.0 - numerator / (xx.norm() * yy.norm() + 1e-12)


def gird_relational_loss(student_states, teacher_states, layers, *, gram_weight=0.0, cka_weight=0.0, subsample=128):
    """Average the enabled GIRD losses over decoder layers and detach their metrics."""
    first = student_states[0]
    loss = first.new_zeros((), dtype=torch.float32)
    gram_metric = cka_metric = None
    if gram_weight <= 0.0 and cka_weight <= 0.0:
        return loss, gram_metric, cka_metric
    if not layers:
        raise ValueError("GIRD requires at least one decoder layer")
    indices = subsample_nonsink_indices(first.size(1), subsample, device=first.device)
    if gram_weight > 0.0:
        gram = torch.stack([gram_mse_nonsink(student_states[i], teacher_states[i], indices) for i in layers]).mean()
        loss = loss + gram_weight * gram
        gram_metric = gram.detach()
    if cka_weight > 0.0:
        cka = torch.stack([linear_cka_nonsink(student_states[i], teacher_states[i], indices) for i in layers]).mean()
        loss = loss + cka_weight * cka
        cka_metric = cka.detach()
    return loss, gram_metric, cka_metric


