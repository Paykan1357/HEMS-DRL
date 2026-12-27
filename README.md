# Continuous Action Deep Reinforcement Learning for Residential Home Energy Management Systems

[![Python 3.8+](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

This repository contains the official implementation of the paper **"Continuous Action Deep Reinforcement Learning for Residential Home Energy Management Systems"** . The code provides a complete framework for training and evaluating continuous-action DRL algorithms (SAC, TD3, ACKTR) for home energy management systems (HEMS).

## 📋 Overview

This framework formulates the HEMS problem as a continuous-state, continuous-action Markov decision process (MDP) that coordinates:

- Battery storage (charge/discharge)
- Grid power exchange (import/export)
- Photovoltaic (PV) utilization
- Controllable loads
- HVAC thermal comfort control

The multi-objective reward function minimizes electricity cost while balancing thermal comfort, battery degradation, unmet demand, and PV self-consumption.
## 📄 Citation

If you use this code or find it useful in your research, please cite our paper:

**Plain text:**
> K. Paykan, "Continuous action deep reinforcement learning for residential home energy management systems," *Applied Soft Computing*, 2026.

**BibTeX:**
```bibtex
@article{paykan2026continuous,
  title={Continuous action deep reinforcement learning for residential home energy management systems},
  author={Paykan, Kamal},
  journal={Applied Soft Computing},
  year={2026},
  publisher={Elsevier}
}
DOI:10.1016/j.asoc.2026.117071

## 📁 Repository Structure
