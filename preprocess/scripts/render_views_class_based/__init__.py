"""
Preprocess render views module.

Render five scene views (top, left, right, up, down) for 3D grounding.
"""

from .mesh_align import MeshAligner

__all__ = [
    'MeshAligner',
]
