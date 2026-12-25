"""Configurable single-label semantic classification."""

from .classifier import Classifier
from .client import DecisionError
from .prediction import Prediction

__all__ = ["Classifier", "DecisionError", "Prediction"]
