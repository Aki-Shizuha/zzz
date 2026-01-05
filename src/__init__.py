"""
Landmark-to-Blendshape Transformer Package

A deep learning system for converting facial landmarks to blendshape weights
using transformer architecture.
"""

__version__ = '0.1.0'
__author__ = 'Landmark-Blendshape Transformer Team'

from . import model
from . import loss
from . import data
from . import utils

__all__ = ['model', 'loss', 'data', 'utils']
