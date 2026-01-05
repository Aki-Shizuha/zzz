# Landmark-to-Blendshape Transformer

A deep learning system for converting facial landmarks to blendshape weights using transformer architecture. Designed for driving 3D virtual characters (VRM models) with accurate and smooth facial expressions, including support for exaggerated R18/anime-style expressions.

## 🎯 Key Features

- **View-Invariant**: Uses relative distances between landmarks to handle different camera angles
- **Temporal Smoothing**: Transformer-based temporal modeling eliminates jitter and fills in occlusions
- **Style-Aware**: Supports different expression intensities from subtle to highly exaggerated (R18)
- **Optimized for RTX 4080**: Mixed precision training, large batch sizes, efficient inference
- **Production Ready**: Includes streaming mode for real-time applications and batch mode for offline processing

## 🏗️ Architecture

### Core Components

1. **Feature Embedding Layer**
   - Computes relative distances between facial landmarks
   - Maps 3D coordinates to high-dimensional feature space (256D)
   - Includes positional encoding for temporal information

2. **Temporal Transformer Encoder**
   - 4-6 layers of multi-head self-attention
   - Learns correlations between facial features (e.g., eye squint affects cheek)
   - Temporal context allows prediction smoothing and occlusion handling
   - Optional bidirectional processing for offline video

3. **Stylization Head**
   - Residual blocks for stable training
   - Predicts corrections to base blendshapes
   - Style conditioning for expression intensity control
   - Outputs 52 ARKit + custom blendshapes

### Loss Functions

- **Reconstruction Loss**: MSE/MAE for accurate predictions
- **Symmetry Loss**: Enforces left-right facial symmetry
- **Temporal Smoothing Loss**: Penalizes jitter across frames
- **Physical Constraint Loss**: Prevents impossible facial configurations
- **Perceptual Loss**: Weights important blendshapes (eyes, mouth) higher

## 📦 Installation

### Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.8+ (for GPU acceleration)
- 16GB+ GPU memory (RTX 4080 recommended)

### Setup

```bash
# Clone repository
git clone https://github.com/yourusername/landmark-blendshape-transformer.git
cd landmark-blendshape-transformer

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

## 🚀 Quick Start

### 1. Generate Synthetic Training Data

Use Blender to generate perfect training data from your 3D character:

```bash
blender --background --python blender/generate_synthetic_data.py -- \
    --character "YourCharacterName" \
    --output_dir ./data/synthetic \
    --num_samples 10000 \
    --seq_len 15
```

This creates landmark-blendshape pairs with various expression combinations.

### 2. Train the Model

```bash
python scripts/train.py --config config/default.yaml
```

For R18/exaggerated expressions:

```bash
python scripts/train.py --config config/r18_exaggerated.yaml
```

Monitor training with TensorBoard:

```bash
tensorboard --logdir outputs/default_experiment/logs
```

### 3. Evaluate the Model

```bash
python scripts/evaluate.py \
    --checkpoint outputs/default_experiment/checkpoints/best_model.pth \
    --data data/val.hdf5 \
    --output_dir eval_results
```

### 4. Run Inference

**Batch inference** (for pre-recorded videos):

```bash
python scripts/inference.py \
    --checkpoint outputs/default_experiment/checkpoints/best_model.pth \
    --input landmarks.npy \
    --output blendshapes.npy \
    --mode batch \
    --style_level 5
```

**Streaming inference** (for real-time):

```bash
python scripts/inference.py \
    --checkpoint outputs/default_experiment/checkpoints/best_model.pth \
    --input landmarks.npy \
    --output blendshapes.npy \
    --mode streaming \
    --style_level 5
```

## 📊 Data Format

### Input: Facial Landmarks

The model expects 3D facial landmarks from MediaPipe (468 points) or OpenSeeFace (70 points):

```python
landmarks.shape = (num_frames, num_landmarks, 3)  # (x, y, z) coordinates
```

### Output: Blendshape Weights

The model outputs blendshape weights for each frame:

```python
blendshapes.shape = (num_frames, num_blendshapes)
# Values in range [0, 1]
# First 52: ARKit standard blendshapes
# Remaining: Custom blendshapes for R18/special effects
```

### Training Data Structure

Datasets are stored in HDF5 format for efficiency:

```python
{
    'landmarks': (num_samples, seq_len, num_landmarks, 3),
    'blendshapes': (num_samples, seq_len, num_blendshapes),
    'style_labels': (num_samples,)  # Optional: 0-9 for style intensity
}
```

## ⚙️ Configuration

Edit `config/default.yaml` to customize:

```yaml
model:
  embed_dim: 256              # Embedding dimension
  num_transformer_layers: 6   # Number of transformer layers
  num_heads: 8                # Attention heads
  seq_len: 15                 # Sequence length

training:
  batch_size: 32              # Increase to 64-128 for RTX 4080
  num_epochs: 100
  use_amp: true               # Mixed precision (FP16)

loss:
  smoothing_weight: 0.3       # Increase for smoother predictions
  symmetry_weight: 0.5        # Decrease for asymmetric expressions
```

## 🎨 Blender Integration

### Setting Up Your Character

1. Import your VRM/FBX character into Blender
2. Ensure ARKit-compatible blendshapes are present
3. Create a vertex group called "facial_landmarks" with key facial feature vertices
4. Run the data generation script

### Custom Blendshapes

For R18 or custom expressions, add additional shape keys to your character:

- `tongue_length` - Extended tongue
- `eye_vibrate` - Eye trembling effect
- `mouth_extreme_wide` - Exaggerated mouth opening
- etc.

The model will learn to predict these alongside standard ARKit blendshapes.

## 📈 Training Tips for RTX 4080

### Optimal Settings

```yaml
training:
  batch_size: 64              # RTX 4080 16GB can handle this
  use_amp: true               # Essential for performance
  num_workers: 6              # Utilize CPU cores

model:
  embed_dim: 256              # Good balance of quality/speed
  num_transformer_layers: 6   # Increase to 8 for complex data
```

### Expected Training Time

- **10K samples**: ~30 minutes per epoch
- **100K samples**: ~4-5 hours per epoch
- **Convergence**: 30-50 epochs typically

### Memory Usage

- Model size: ~50-100 MB
- Training memory: ~8-12 GB (batch_size=64)
- Inference memory: ~2 GB

## 🔬 Advanced Features

### Bidirectional Processing (Offline Videos)

For best quality on pre-recorded videos:

```yaml
model:
  bidirectional: true
```

This allows the model to use future frames for better predictions but cannot be used in real-time.

### Style Conditioning

Control expression intensity at inference time:

```python
model.predict(landmarks, style_level=7)  # 0=subtle, 9=extreme
```

### Adaptive Loss Weighting

Enable automatic loss weight learning:

```python
from src.loss import AdaptiveLossWeighting

loss_weighter = AdaptiveLossWeighting(num_losses=5)
total_loss = loss_weighter([recon_loss, sym_loss, smooth_loss, ...])
```

## 📝 Supported Landmark Formats

- **MediaPipe Face Mesh**: 468 landmarks (recommended)
- **OpenSeeFace**: 70 landmarks
- **Custom**: Define your own landmark indices

## 🎯 Use Cases

1. **VTubing**: Real-time facial animation for virtual YouTubers
2. **Animation**: Automated facial rigging from performance capture
3. **Games**: Player expression mirroring in VR/AR
4. **Metaverse**: Avatar facial animation from webcam
5. **R18 Content**: Exaggerated expressions for adult content creation

## 🤝 Contributing

Contributions welcome! Areas for improvement:

- Additional landmark detector support
- More blendshape systems (Facial Action Coding System, etc.)
- Optimization for mobile/web deployment
- Better handling of extreme head poses

## 📄 License

MIT License - feel free to use in commercial projects.

## 🙏 Acknowledgments

- ARKit face tracking specification
- MediaPipe for landmark detection
- VRM format for character models
- Transformer architecture from "Attention Is All You Need"

## 📞 Support

For questions or issues:
- Open an issue on GitHub
- Check the documentation in `docs/`
- Join our Discord community

## 🗺️ Roadmap

- [ ] Mobile deployment (ONNX/TensorRT export)
- [ ] Web inference (ONNX.js/TensorFlow.js)
- [ ] Fine-tuning on specific character types
- [ ] Multi-character training
- [ ] Voice-driven blendshape prediction
- [ ] Integration with Unity/Unreal Engine

---

**Built with ❤️ for the VTubing and 3D character animation community**
