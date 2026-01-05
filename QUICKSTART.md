# Quick Start Guide

This guide will get you up and running in 15 minutes.

## Prerequisites

- RTX 4080 or similar GPU (16GB+ VRAM)
- Python 3.8+
- Blender 3.0+ (for data generation)
- A 3D character model with ARKit blendshapes (VRM or FBX)

## Step-by-Step Setup

### 1. Installation (5 minutes)

```bash
# Clone and setup
git clone https://github.com/yourusername/landmark-blendshape-transformer.git
cd landmark-blendshape-transformer
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 2. Generate Training Data (30 minutes)

#### Option A: Using Blender (Recommended)

```bash
# Open Blender with your character model
blender your_character.blend

# In Blender's Python console or script editor:
import sys
sys.path.append('/path/to/landmark-blendshape-transformer')

# Run data generation
exec(open('blender/generate_synthetic_data.py').read())

# Or use command line:
blender --background your_character.blend \
    --python blender/generate_synthetic_data.py -- \
    --character "CharacterMeshName" \
    --output_dir ./data/train \
    --num_samples 10000 \
    --seq_len 15
```

#### Option B: Use Pre-recorded Data

If you have videos with face tracking:

```python
import numpy as np
from src.data.preprocessing import (
    load_mediapipe_landmarks,
    create_sequences,
    save_dataset_hdf5
)

# Load landmarks from your tracking software
landmarks = load_mediapipe_landmarks('tracking_output.json')

# Load corresponding blendshapes (from your character rig)
blendshapes = np.load('blendshapes.npy')

# Create sequences
landmarks_seq, blendshapes_seq = create_sequences(
    landmarks, blendshapes,
    seq_len=15, stride=1
)

# Save as HDF5
save_dataset_hdf5(
    'data/train.hdf5',
    landmarks_seq[:8000],
    blendshapes_seq[:8000]
)

save_dataset_hdf5(
    'data/val.hdf5',
    landmarks_seq[8000:],
    blendshapes_seq[8000:]
)
```

### 3. Train the Model (2-4 hours)

```bash
# Edit config if needed
nano config/default.yaml

# Start training
python scripts/train.py --config config/default.yaml

# Monitor progress in another terminal
tensorboard --logdir outputs/default_experiment/logs
```

**Expected output:**
```
Creating model...
Model created with 12,345,678 parameters
Model size: 47.23 MB
Loading datasets...
Train samples: 8000
Val samples: 2000

Starting training for 100 epochs
Device: cuda
Mixed precision: True
--------------------------------------------------------------------------------
Epoch 0/100
100%|████████| 250/250 [00:45<00:00,  5.52it/s, loss=0.023456]
Validation
100%|████████| 63/63 [00:08<00:00,  7.23it/s]

Train - loss: 0.0245 | recon: 0.0198 | sym: 0.0023 | smooth: 0.0012
Val - loss: 0.0189 | mae: 0.0156 | correlation: 0.9234
```

### 4. Evaluate the Model (2 minutes)

```bash
python scripts/evaluate.py \
    --checkpoint outputs/default_experiment/checkpoints/best_model.pth \
    --data data/val.hdf5 \
    --output_dir eval_results
```

Check `eval_results/` for:
- `metrics.json` - Quantitative results
- `per_blendshape_mae.png` - Error breakdown
- `sample_predictions.png` - Visual comparison

### 5. Run Inference (1 minute)

```bash
# Convert your video to landmarks first (using MediaPipe, OpenSeeFace, etc.)
# Then run inference:

python scripts/inference.py \
    --checkpoint outputs/default_experiment/checkpoints/best_model.pth \
    --input your_landmarks.npy \
    --output predicted_blendshapes.npy \
    --style_level 5 \
    --mode batch
```

## Troubleshooting

### Out of Memory

Reduce batch size in config:
```yaml
training:
  batch_size: 16  # Reduce from 32
```

### Training Too Slow

Enable mixed precision:
```yaml
training:
  use_amp: true
  num_workers: 6  # Use more CPU cores
```

### Poor Predictions

1. **Check data quality**: Visualize your training samples
2. **Increase smoothing**: `smoothing_weight: 0.5`
3. **Train longer**: Increase `num_epochs: 150`
4. **Larger model**: Increase `embed_dim: 320`

### Jittery Predictions

Increase temporal smoothing:
```yaml
loss:
  smoothing_weight: 0.5  # Increase from 0.3
```

## Next Steps

- Fine-tune on your specific character
- Adjust style levels for different expressions
- Export model for production (ONNX)
- Integrate with Unity/Unreal Engine

## Real-World Example

Complete pipeline for VTubing:

1. **Capture**: Webcam → MediaPipe → landmarks
2. **Predict**: landmarks → Model → blendshapes
3. **Animate**: blendshapes → VRM model → rendered output
4. **Stream**: rendered output → OBS → Platform

Typical latency: **20-30ms** on RTX 4080 (streaming mode)

## Tips for Best Results

1. **Data Diversity**: Generate samples with various expressions
2. **Quality over Quantity**: 10K good samples > 100K noisy samples
3. **Temporal Consistency**: Use longer sequences (20-30 frames) for smoother results
4. **Style Variation**: Train with different style levels (0-9)
5. **Character-Specific**: Fine-tune on your target character

## Support

- Documentation: `docs/`
- Examples: `examples/`
- Issues: GitHub Issues
- Community: Discord

Happy animating! 🎭
