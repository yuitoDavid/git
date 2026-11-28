---
name: body-part-motion-completion
description: Reconstruct a missing joint group from partial robot motions or reference trajectories. Supports custom target-robot joint groups for simulation data, demonstrations, and training references, and includes a runnable continuous joint-angle baseline.
---

# Body-part motion completion

[简体中文](SKILL.md) | English

Reconstruct a missing group of joints from partial robot motions or reference trajectories. Define the groups for the target robot and use the baseline on simulation data, demonstrations, or training references.

Read the [usage guide](使用说明.md) ([English](USAGE.en.md)). The package follows the masked body-part reconstruction idea in Humanoid-VLA Section 3.2. Its code is an independently written NumPy temporal ridge-regression baseline.

1. Establish whether the task is to complete training data, reference trajectories, or observations affected by dropouts. These uses require different inputs and evaluations. This implementation handles continuous joint-angle references with one missing body group at a time.
2. Build the groups from the target project's joint names and export order. Use the same mapping, units, coordinates, and sampling rate for training and testing. Split by complete trajectory or terrain instance before making fixed-length windows.
3. Run the synthetic checks, fit on real training trajectories, and evaluate the hidden group on independent trajectories. Complete trajectories provide supervision, and completion preserves visible groups. Set the number of future frames to 0 for online use.
4. When using the output in control or training, use labels that cover the intended loads, motions, and disturbances. Compare against the existing reference method. Evaluate reconstruction error, task metrics, and failures separately. The usage guide includes single-arm, dual-arm, and PLANC examples.
