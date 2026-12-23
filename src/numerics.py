"""Reject invalid gradients before updates and preserve failure evidence."""
import json
from pathlib import Path

import torch


def checked_optimizer_step(model, optimizer, scaler, max_grad_norm=1.0):
    if max_grad_norm <= 0:
        raise ValueError('max_grad_norm must be positive')
    scaler.unscale_(optimizer)
    parameters = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
    try:
        norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
    except RuntimeError as exc:
        if 'non-finite' not in str(exc):
            raise
        raise FloatingPointError('Nonfinite gradient norm; optimizer update refused') from exc
    scaler.step(optimizer)
    scaler.update()
    return norm


def _summary(tensor):
    value = tensor.detach()
    finite = torch.isfinite(value)
    subset = value[finite].float()
    return dict(shape=list(value.shape), dtype=str(value.dtype),
                nan=int(torch.isnan(value).sum()), inf=int(torch.isinf(value).sum()),
                finite_min=float(subset.min()) if subset.numel() else None,
                finite_max=float(subset.max()) if subset.numel() else None)


def save_failure(model, batch, run_dir, stage, epoch, batch_index, loss, scores=None):
    directory = Path(run_dir) / 'numerical_failures'
    directory.mkdir(parents=True, exist_ok=True)
    stem = directory / f'{stage}_epoch{epoch}_batch{batch_index}'
    def cpu(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu()
        if isinstance(value, (tuple, list)):
            return type(value)(cpu(item) for item in value)
        return value
    report = dict(stage=stage, epoch=epoch, batch=batch_index, loss=_summary(loss),
                  nonfinite_parameters={}, nonfinite_gradients={},
                  batch_snapshot=str(stem.with_suffix('.pt')),
                  exact_dropout_replay=False)
    if scores is not None:
        report['scores'] = _summary(scores)
    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all():
            report['nonfinite_parameters'][name] = _summary(parameter)
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            report['nonfinite_gradients'][name] = _summary(parameter.grad)
    torch.save(dict(batch=cpu(batch), model={name: value.detach().cpu()
                  for name, value in model.state_dict().items()}), stem.with_suffix('.pt'))
    stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
    return stem.with_suffix('.json')
