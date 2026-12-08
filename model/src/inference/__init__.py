"""Inference package — Jetson + Phone edge pipelines.

Top-level imports:
    from src.inference import EdgePipeline, PhonePatchEncoder
"""
from src.inference.edge_pipeline import EdgePipeline
from src.inference.phone_encoder import PhonePatchEncoder

__all__ = ["EdgePipeline", "PhonePatchEncoder"]
