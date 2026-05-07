# DecoTremor

Reference implementation of DecoTremor, a smartphone-based diagnostic aid for PD/ET tremor differentiation using six-channel inertial signals.

## Pipeline

```text
six-channel IMU per task
  [a_x, a_y, a_z, g_x, g_y, g_z]
      -> resample to 100 Hz, 30 s
      -> channel-wise standardization
      -> task-aware augmentation during training
      -> windowing: 29 x 200 x 6
      -> channel-imposed fusion (CIF): 29 x 200 x 10
      -> channel-wise learned gating (CLG): 29 x 200 x 10
      -> 1D ResNet window encoder
      -> 1-layer BiLSTM
      -> task-conditioned attention pooling
      -> explicit tremor-band frequency trend
      -> inter-task aggregation
      -> MLP classifier
```

## Expected Data Layout

```text
data_root/
  ET/
    001/
      resting.xls          # or rest/static
      postural.xls         # or posture/posture1
      finger_to_nose.xls   # or finger-to-nose/finger/motion/kinetic
  PD/
    001/
      ...
```

Each task file must contain six IMU channels:

```text
a_x, a_y, a_z, g_x, g_y, g_z
```

The loader also recognizes common names such as `Linear Acceleration x (m/s^2)` and
`Gyroscope x (rad/s)`. Files without gyroscope channels are rejected to preserve the
six-channel input definition used by the model.

## LOSO Training

```powershell
python .\scripts\train_decotremor.py --data-root E:\path\to\six_channel_data --labels ET PD --variant mobile
```

## Export Mobile ONNX

```powershell
python .\scripts\export_decotremor_onnx.py --data-root E:\path\to\six_channel_data --labels ET PD
```
