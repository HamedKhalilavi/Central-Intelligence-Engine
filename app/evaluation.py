"""Compatibility exports; new code should use :mod:`core.evaluation`."""

from core.evaluation.metrics import evaluate, walk_forward

__all__ = ['evaluate', 'walk_forward']
