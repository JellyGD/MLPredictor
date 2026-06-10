# Stall Predictor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a first working Puffer-based stall prediction training pipeline with tests, a lightweight LSTM model, and ONNX export.

**Architecture:** The package separates dataset preparation, model definition, training, and export. Dataset preparation is pure pandas/numpy logic that can be tested with small in-memory CSV fixtures. Training code consumes generated sample CSV files and keeps model parameters below the 500k target.

**Tech Stack:** Python 3.10+, pandas, numpy, PyTorch, scikit-learn metrics, pytest.

---

### Task 1: Data Preparation

**Files:**
- Create: `src/stall_predictor/data.py`
- Test: `tests/test_data.py`

- [x] Write failing tests for feature and label generation.
- [x] Implement Puffer CSV loading and sample generation.
- [x] Run data tests.

### Task 2: Model

**Files:**
- Create: `src/stall_predictor/model.py`
- Test: `tests/test_model.py`

- [x] Write failing tests for parameter count and forward output shape.
- [x] Implement a 2-layer LSTM classifier.
- [x] Run model tests.

### Task 3: Training and Export

**Files:**
- Create: `src/stall_predictor/train.py`
- Create: `src/stall_predictor/export.py`
- Create: `scripts/prepare_puffer.py`
- Create: `scripts/train.py`
- Create: `scripts/export_onnx.py`

- [x] Implement command-line data preparation.
- [x] Implement training loop and metrics.
- [x] Implement ONNX export helper.

### Task 4: Project Packaging

**Files:**
- Create: `pyproject.toml`
- Create: `README.md`
- Create: `.gitignore`

- [x] Add package metadata and dependencies.
- [x] Document dataset layout and commands.
- [x] Run tests.
