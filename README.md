# DecoTremor: Smartphone-based Diagnostic Aid for Parkinson's Disease and Essential Tremor Differentiation

Official implementation for our paper:

**DecoTremor: Smartphone-based Diagnostic Aid for Parkinson's Disease and Essential Tremor Differentiation**

DecoTremor is a non-invasive smartphone-based tremor assessment system for assisting Parkinson's disease (PD) and essential tremor (ET) differentiation. It uses the built-in accelerometer and gyroscope of commodity smartphones to collect six-axis inertial signals during standard tremor examination tasks, including resting, postural holding, and finger-to-nose movement.

The system is built around a hierarchical modeling framework. First, **Task-Aware Signal Preparation** improves the robustness of smartphone inertial signals through task-specific augmentation, channel-imposed fusion, and multi-channel representation construction. Second, **Intra-task Modeling** captures local oscillatory patterns, cross-window temporal evolution, and explicit frequency trends within each task. Third, **Inter-task Aggregation** explicitly models tremor response differences across task conditions to capture clinically meaningful cross-task tremor contrast.

This repository will include the implementation of DecoTremor, including smartphone inertial signal preprocessing, task-aware signal preparation, intra-task tremor modeling, inter-task aggregation, PD/ET classification, and Android-side ONNX deployment.

**Coming soon.**
