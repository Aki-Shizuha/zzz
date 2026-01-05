# VRChat Unified Expressions Support

Complete guide for using the Landmark-to-Blendshape Transformer with VRChat avatars.

## Overview

This system provides **full Unified Expressions (UE) support** for VRChat avatars, enabling:
- **142 facial parameters** (vs ARKit's 52)
- Complete **tongue control** (18 parameters)
- Accurate **iris tracking** for realistic gaze
- **Multi-angle training** for view-robust predictions
- **Real-time OSC streaming** to VRChat
- Support for **R18 and exaggerated expressions**

## Unified Expressions vs ARKit

### What Makes UE Better?

| Feature | ARKit (52 params) | Unified Expressions (142 params) |
|---------|-------------------|----------------------------------|
| **Tongue Control** | 1 basic parameter | 18 detailed parameters |
| **Eye Gaze** | 8 parameters | 12 parameters + iris tracking |
| **Mouth Detail** | 20 parameters | 45 parameters |
| **Asymmetry Support** | Limited | Full left/right separation |
| **R18/Exaggerated** | ❌ | ✅ Specialized support |

### Key UE Advantages

1. **Complete Tongue Control**
   - `TongueOut`, `TongueCurlUp`, `TongueUp/Down/Left/Right`
   - `TongueRoll`, `TongueTwist`, `TongueBend`
   - `TongueMorphUpLeft/Right`, `TongueLongStep1/2`
   - Perfect for R18 expressions

2. **Enhanced Eye Control**
   - Iris position tracking
   - Eye dilation/constriction
   - Lid tightening
   - Eye tremor detection (for "lost focus" effects)

3. **Detailed Mouth Shapes**
   - Separate upper/lower lip controls
   - Lip bite, lip suck, lip funnel
   - Fine mouth corner control
   - Pucker vs funnel differentiation

## Quick Start for VRC

### 1. Generate VRC Training Data

In Blender with your VRC avatar:

```bash
blender --background your_vrc_avatar.blend \
    --python blender/generate_vrc_training_data.py -- \
    --character "Body" \
    --output_dir ./data/vrc \
    --num_samples 10000 \
    --num_angles 4 \
    --seq_len 20
```

This generates **multi-angle training data**:
- Front view (normal face capture)
- Side views (handles head turns)
- Top view (handles looking up)
- Bottom view (handles looking down)

### 2. Train VRC Model

```bash
python scripts/train_vrc.py --config config/vrc_unified_expressions.yaml
```

Expected training time on RTX 4080:
- **10K samples**: ~1 hour per epoch
- **Convergence**: 50-80 epochs
- **Total**: 50-80 hours

### 3. Real-Time VRChat Control

```bash
python scripts/vrc_realtime.py \
    --checkpoint outputs/vrc/checkpoints/best_vrc_model.pth \
    --osc_ip 127.0.0.1 \
    --osc_port 9000 \
    --fps 60 \
    --camera_id 0
```

**Controls:**
- `Q`: Quit
- `+/-`: Adjust expression intensity (style level 0-9)

## VRC Model Architecture

### Specialized Components

1. **Enhanced Feature Extractor**
   ```
   Landmarks → [Eye Offset, Mouth Ratio, Iris Position, Mouth Color] → Features
   ```
   - Eye center offset (for gaze accuracy)
   - Mouth aspect ratio (for open/closed detection)
   - Iris position (relative to eye corners)
   - Mouth region color (for tongue detection)

2. **Tongue Detector Branch**
   ```
   Features + Mouth Color → Tongue Detector → 18 Tongue Parameters
   ```
   - Detects red/pink pixels in mouth region
   - Predicts tongue activation probability
   - Outputs all 18 tongue parameters
   - Critical for R18 expressions

3. **Iris Tracker**
   ```
   Iris Position → Iris Tracker → Eye Look Parameters
   ```
   - Maps iris position to gaze direction
   - Handles extreme eye movements
   - Compensates for head rotation

4. **Eye Tremor Detector**
   ```
   Eye Position Sequence → TCN → Tremor Parameters
   ```
   - Detects micro-movements
   - Useful for "lost focus" or "rolled eyes" effects
   - Temporal convolutional network (TCN)

### VRC Transformer Pipeline

```
Input Landmarks (20 frames × 468 points × 3D)
    ↓
Enhanced Feature Extraction
    ↓
Base Embedding (320D) + Enhanced Features (13D)
    ↓
Fusion Layer (320D)
    ↓
8-Layer Transformer Encoder (Bidirectional)
    ↓
┌──────────────────┬───────────────┬─────────────┐
│  Main UE Head    │ Tongue Head   │ Iris Head   │
│  (142 params)    │ (18 params)   │ (12 params) │
└──────────────────┴───────────────┴─────────────┘
    ↓
Prediction Fusion
    ↓
Output: 142 Unified Expression Values
```

## OSC Integration with VRChat

### Setup VRChat OSC

1. Enable OSC in VRChat:
   - Launch VRChat
   - Enable OSC in settings (default port: 9000)

2. Configure your avatar:
   - Add Unified Expression parameters to avatar descriptor
   - Use VRCFaceTracking or similar for parameter setup

3. Test connection:
   ```bash
   # Send test parameter
   python -c "
   from src.utils.osc_client import VRChatOSCClient
   client = VRChatOSCClient()
   client.send_parameter('TongueOut', 1.0)
   "
   ```

### OSC Protocol Details

**Address format**: `/avatar/parameters/{parameter_name}`

**Example messages**:
```
/avatar/parameters/EyeClosedLeft → 0.5 (float)
/avatar/parameters/TongueOut → 1.0 (float)
/avatar/parameters/MouthSmileLeft → 0.8 (float)
```

**Send rate**: 60 Hz (configurable)

## Multi-Angle Training Strategy

### Why Multi-Angle?

Single-angle training fails when the head turns because:
- Landmarks get distorted (foreshortening)
- Some landmarks become occluded
- Depth information is lost

Multi-angle training solves this by teaching the model:
- "Side view with squished face = normal expression + head turn"
- "Occluded landmarks can be inferred from visible ones"
- "Expression weights are view-invariant"

### Training Data Structure

```python
# For each sample:
{
    'landmarks_angle_0': (20, 468, 3),  # Front view
    'landmarks_angle_1': (20, 468, 3),  # Side-left view
    'landmarks_angle_2': (20, 468, 3),  # Top view
    'landmarks_angle_3': (20, 468, 3),  # Side-right view
    'ue_values': (20, 142),             # Ground truth (same for all angles!)
    'style_level': int                   # 0-9 expression intensity
}
```

### Multi-Angle Loss

```python
# Train on all angles with consistency loss
for angle in angles:
    predictions = model(landmarks[angle])
    main_loss = criterion(predictions, targets)

    # Consistency between angles
    consistency_loss = MSE(predictions[angle_0], predictions[angle_1])

    total_loss = main_loss + 0.3 * consistency_loss
```

## R18 Expression Optimization

### Tongue Detection

The tongue detector uses:
1. **Mouth region color analysis**: Detects red/pink pixels
2. **Shape analysis**: Recognizes tongue protrusion patterns
3. **Temporal tracking**: Smooths tongue motion
4. **Activation gate**: Binary classifier for "tongue visible" vs "not visible"

### Training for R18

1. **High style levels (7-9)**:
   ```yaml
   # In config
   data:
     augment_train: true
     style_range: [7, 9]  # Force R18 expressions
   ```

2. **Tongue-specific loss**:
   ```python
   loss:
     tongue_weight: 0.8  # Emphasize tongue accuracy
     symmetry_weight: 0.1  # Allow asymmetry for extreme expressions
   ```

3. **Generate extreme expressions**:
   ```python
   # In Blender data generation
   if style_level >= 7:
       # Activate tongue parameters
       tongue_out = random.uniform(0.7, 1.0)
       tongue_curl = random.uniform(0.5, 1.0)
       # Exaggerate mouth opening
       jaw_open = random.uniform(0.8, 1.0)
   ```

## Performance Optimization

### RTX 4080 Settings

```yaml
training:
  batch_size: 48  # Max for VRC model on 4080
  use_amp: true   # Mixed precision (FP16)
  num_workers: 6  # CPU cores for data loading

model:
  embed_dim: 320  # Balance quality vs speed
  num_transformer_layers: 8  # 6-10 layers optimal
```

### Real-Time Inference

**Target: 60 FPS on RTX 4080**

Optimizations:
- FP16 inference: ~2x speedup
- Batch size 1: Minimal latency
- Sequence buffer: Only process new frames
- OSC rate limiting: Match VRChat refresh rate

Typical performance:
- **Inference**: ~5ms per frame
- **MediaPipe**: ~10ms per frame
- **OSC transmission**: <1ms
- **Total latency**: ~20-30ms (real-time!)

### TensorRT Acceleration (Future)

Export to TensorRT for 200+ FPS:
```python
import torch.onnx
import tensorrt as trt

# Export to ONNX
torch.onnx.export(model, dummy_input, "vrc_model.onnx")

# Convert to TensorRT
# (TensorRT conversion code)
```

## Troubleshooting

### Common Issues

**Issue**: Tongue not detected
- Solution: Ensure mouth region has enough light
- Check mouth color detection threshold
- Increase `tongue_weight` in config

**Issue**: Jittery predictions
- Solution: Increase `smoothing_weight` in config
- Use longer sequences (`seq_len: 25-30`)
- Enable bidirectional mode

**Issue**: Wrong expressions on head turn
- Solution: Train with multi-angle data
- Increase number of camera angles
- Add more side-view samples

**Issue**: OSC not connecting
- Solution: Check VRChat OSC port (default 9000)
- Verify IP address (127.0.0.1 for local)
- Enable OSC in VRChat settings

## Advanced Features

### Custom Blendshape Mapping

If your avatar uses custom parameter names:

```python
from src.model.vrc_unified_expressions import UNIFIED_EXPRESSIONS

# Create custom mapping
custom_mapping = {
    'EyeClosedLeft': 'v_aa',  # Your avatar's parameter name
    'TongueOut': 'v_tongue',
    # ... map all 142 parameters
}

# Use in OSC client
for i, ue_name in enumerate(UNIFIED_EXPRESSIONS):
    custom_name = custom_mapping.get(ue_name, ue_name)
    osc_client.send_parameter(custom_name, predictions[i])
```

### Style Level Control

Dynamically adjust expression intensity:

```python
# In real-time script
if user_input == 'subtle':
    style_level = 3  # Subtle expressions
elif user_input == 'normal':
    style_level = 5  # Normal expressions
elif user_input == 'r18':
    style_level = 9  # Extreme/R18 expressions
```

### Hybrid Tracking

Combine with other tracking systems:

```python
# Get base expression from transformer
ue_values = model.predict(landmarks)

# Override specific parameters from other trackers
ue_values[eye_look_indices] = eye_tracker.get_gaze()
ue_values[tongue_indices] = tongue_camera.detect_tongue()

# Send combined result
osc_client.send_unified_expressions(ue_values)
```

## Comparison with Other Systems

| Feature | This System | VRCFaceTracking | MediaPipe Face Mesh | iPhone ARKit |
|---------|-------------|-----------------|---------------------|--------------|
| Parameters | 142 (UE) | 142 (UE) | 468 landmarks | 52 (ARKit) |
| Tongue Control | ✅ 18 params | ✅ Basic | ❌ | ✅ 1 param |
| View Robustness | ✅ Multi-angle | ⚠️ Limited | ⚠️ Front only | ✅ TrueDepth |
| R18 Support | ✅ Specialized | ⚠️ Limited | ❌ | ❌ |
| Custom Training | ✅ | ❌ | ❌ | ❌ |
| Hardware | RTX 4080 | Varies | Any | iPhone X+ |
| Latency | 20-30ms | 30-50ms | 15-25ms | 5-10ms |

## Resources

- [Unified Expressions Specification](https://github.com/benaclejames/VRCFaceTracking/wiki/Unified-Expressions)
- [VRChat OSC Documentation](https://docs.vrchat.com/docs/osc-overview)
- [MediaPipe Face Mesh](https://google.github.io/mediapipe/solutions/face_mesh.html)

## Support

For VRC-specific issues:
- Check avatar has UE parameters configured
- Verify OSC connection to VRChat
- Test with simple parameter first (`TongueOut`)
- Join our Discord for VRC community support

---

**Ready to bring your VRC avatar to life!** 🎭
