"""
Unit tests for model components.
"""

import torch
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import (
    LandmarkFeatureEmbedding,
    TemporalTransformerEncoder,
    StylizationHead,
    LandmarkBlendshapeTransformer,
    create_model
)


def test_feature_embedding():
    """Test feature embedding layer."""
    embed_layer = LandmarkFeatureEmbedding(
        num_landmarks=468,
        embed_dim=256
    )

    # Create dummy input
    batch_size, seq_len = 2, 15
    landmarks = torch.randn(batch_size, seq_len, 468, 3)

    # Forward pass
    output = embed_layer(landmarks)

    assert output.shape == (batch_size, seq_len, 256)


def test_transformer_encoder():
    """Test transformer encoder."""
    encoder = TemporalTransformerEncoder(
        embed_dim=256,
        num_heads=8,
        num_layers=6
    )

    # Create dummy input
    batch_size, seq_len = 2, 15
    x = torch.randn(batch_size, seq_len, 256)

    # Forward pass
    output = encoder(x)

    assert output.shape == (batch_size, seq_len, 256)


def test_stylization_head():
    """Test stylization head."""
    head = StylizationHead(
        input_dim=256,
        num_arkit_blendshapes=52,
        num_custom_blendshapes=20
    )

    # Create dummy input
    batch_size, seq_len = 2, 15
    x = torch.randn(batch_size, seq_len, 256)

    # Forward pass
    output = head(x)

    assert 'blendshapes' in output
    assert 'arkit' in output
    assert 'custom' in output
    assert output['blendshapes'].shape == (batch_size, seq_len, 72)
    assert output['arkit'].shape == (batch_size, seq_len, 52)
    assert output['custom'].shape == (batch_size, seq_len, 20)


def test_full_model():
    """Test complete model."""
    model = LandmarkBlendshapeTransformer(
        num_landmarks=468,
        embed_dim=256,
        num_transformer_layers=6,
        num_heads=8
    )

    # Create dummy input
    batch_size, seq_len = 2, 15
    landmarks = torch.randn(batch_size, seq_len, 468, 3)

    # Forward pass
    output = model(landmarks)

    assert 'blendshapes' in output
    assert output['blendshapes'].shape == (batch_size, seq_len, 72)


def test_model_creation_from_config():
    """Test model creation from config."""
    config = {
        'num_landmarks': 468,
        'embed_dim': 256,
        'num_transformer_layers': 6,
        'num_heads': 8,
        'num_arkit_blendshapes': 52,
        'num_custom_blendshapes': 20,
        'dropout': 0.1
    }

    model = create_model(config)

    assert isinstance(model, LandmarkBlendshapeTransformer)
    assert model.get_num_parameters() > 0


def test_model_with_style_conditioning():
    """Test model with style conditioning."""
    model = LandmarkBlendshapeTransformer(
        num_landmarks=468,
        embed_dim=256
    )

    batch_size, seq_len = 2, 15
    landmarks = torch.randn(batch_size, seq_len, 468, 3)
    style_level = torch.tensor([3, 7], dtype=torch.long)

    output = model(landmarks, style_level=style_level)

    assert output['blendshapes'].shape == (batch_size, seq_len, 72)


if __name__ == '__main__':
    pytest.main([__file__])
