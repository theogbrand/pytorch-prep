# Robotics - Fundamental Topics

A focused guide covering the key topics in modern robotics, from architectures and data collection to simulation and deployment. Based on [Adam Patni's Robotics Deep Dive](https://www.adampatni.com/posts/robotics_deep_dive/).

---

## 1. Architectures & Systems

### Core Concept
Modern robotic systems increasingly use hierarchical generalist policies — a "two-brain" architecture where a high-level planner (often a VLM) handles reasoning and a low-level controller handles real-time motor execution.

### Key Models
- **π0 / π0.5**: Cross-embodiment generalist policies from Physical Intelligence. π0.5 adds a planning layer for multi-step task decomposition
- **HiRobot**: Hierarchical architecture with explicit planning layer separating reasoning from control
- **Tightly fused VLAs**: Vision-Language-Action models for task-specific robots that merge perception and action into a single model

### Architecture Patterns
- **Hierarchical (two-brain)**: VLM planner → low-level action policy
- **End-to-end VLA**: Single model maps observations directly to actions
- **Hybrid stack**: Foundation model API + custom fine-tuned controller

---

## 2. Action Tokenization & Control

### Core Concept
Action tokenization converts continuous robot actions (joint angles, end-effector poses) into discrete tokens that transformers can process, bridging the gap between language model architectures and physical control.

### Key Approaches
- **Action Chunking Transformer (ACT)**: Predicts sequences of future actions in chunks rather than one-at-a-time, reducing compounding errors
- **FAST Tokenizer**: Enables fine-grained control through improved action discretization
- **BEAST (B-spline tokens)**: Encodes actions as smooth B-spline trajectories, ensuring physically plausible and smooth robot motions

### Latency Considerations
| Use Case | Latency Bound |
|---|---|
| Dexterous manipulation | < 10ms |
| Mobile navigation | < 100ms |
| Teleoperation | < 50ms |
| Swarm robotics | < 200ms |

---

## 3. Data Collection & Scaling

### The Data Challenge
Unlike LLMs which can train on internet-scale text, robotics data is multimodal (language, audio, vision, forces, joint angles, trajectories) and must be collected through physical interaction with the real world.

### Collection Methods
- **Teleoperation**: Human operates robot remotely to demonstrate tasks — standard industrial pipeline
- **DEXOP (Perioperation)**: Operator wears exoskeleton that mirrors hand movements onto robot hand, producing higher-quality data per unit time than standard teleoperation
- **EgoZero (Human-as-sensor)**: Uses smart glasses and tactile gloves to capture demonstrations directly from human sight and touch, without needing the robot during collection
- **DiffusionRL**: Enriches existing datasets through diffusion-based data augmentation
- **Mimic-one**: Staged failure methodology — intentionally captures failure cases as valuable training signal
- **Dex1B**: Billion-scale demonstration generation for dexterous manipulation

### Key Insight
Every path to robotic intelligence runs through the problem of data. The multimodal, embodied nature of robotics data makes it fundamentally harder to scale than text or image data.

---

## 4. Simulation & World Models

### Physics-Driven Simulators
Simulation addresses the finiteness of real-world data by generating synthetic experience at scale.

- **Sim-to-real gap**: The core challenge — policies trained in simulation must transfer to messy real-world conditions
- **ASAP**: Error correction approach for closing the sim-to-real gap
- **Pixie**: Predicts physical properties of objects to improve simulation fidelity
- **ManiSkill3**: Efficient vision-based manipulation training in simulation

### World Models
World models let robots "imagine" future states before acting, reducing the need for real-world trial-and-error.

- **GAIA-2**: Generates synthetic multi-camera views for training autonomous systems
- **Genie 3**: Creates interactive virtual worlds for robot training
- **V-JEPA**: Internet-scale video pretraining for learning physical world representations
- **Sim2Real RL**: Uses automated reward functions to bridge simulation and reality

---

## 5. Evaluation & Benchmarks

### Core Concept
Evaluating general-purpose robots is fundamentally harder than evaluating LLMs — there is no single "benchmark dataset" and a large gap exists between system-level and model-level evaluation.

### Approaches
- **RoboArena**: Crowdsourced, double-blind testing of robot policies — collaborative effort among major labs to democratize evaluation
- **Learned observers**: Using trained models to automatically evaluate robot behavior rather than relying on manual human scoring
- **System-level vs model-level**: Distinguishing between evaluating the full robot stack (hardware + software + environment) versus evaluating the policy model in isolation

---

## 6. Industry Landscape

### Deployment Settings
- **Consumer**: Companies building robots for home use — high difficulty due to unstructured environments
- **Industrial (verticalized)**: Robotics-as-a-service for specific verticals (warehousing, manufacturing) — most near-term viable
- **Generalist foundation models**: Labs building large cross-embodiment models, likely delivered as APIs

### Key Players
- **Foundation Model Labs**: Physical Intelligence, DeepMind, Skild, WorldLabs, NVIDIA (GR00T)
- **Open-weight releases**: π0/π0.5, GR00T N1 lower entry barriers but training still demands diverse robot fleets, months of data, and large compute
- **Verticalized companies**: Focused on specific deployment domains with fine-tuned models

### Model Strategy
- **Foundation model API**: Capital-intensive, broadly applicable frontier models sold as API access
- **Fine-tuning**: Adapting open-weight foundation models to specific robots and tasks
- **Hybrid stack**: Foundation model for high-level reasoning + custom low-level controller

---

## Resources

- **[Adam Patni's Robotics Deep Dive](https://www.adampatni.com/posts/robotics_deep_dive/)**: Comprehensive overview of the robotics frontier
- **[aapatni/robotics-deep-dive-2025](https://github.com/aapatni/robotics-deep-dive-2025)**: Accompanying GitHub repo with paper notes
