"""Persona generation package: archive-style dossier per personaDesign.md."""
from .sampler import sample_persona, Persona
from .renderer import render_dossier

__all__ = ["sample_persona", "render_dossier", "Persona"]
