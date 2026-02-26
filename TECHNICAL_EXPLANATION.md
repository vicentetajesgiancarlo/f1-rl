# F1 RL Race Car — Technical Documentation

This document provides a deep dive into the architecture, environment design, and mathematical foundations of the reinforcement learning model used in this project.

---

## 1. Project Architecture


- **Environment (`race_car_env.py`)**: A custom Python class inheriting from `gymnasium.Env`. It simulates the physics of the car and handles the discrete logic of the race track (checkpoints, laps).
- **Core Algorithm**: We use **Proximal Policy Optimization (PPO)**, implemented via the **Stable Baselines 3** library.
- **Frontend**: A Pygame-based suite including a track editor, a manual driving mode, and a training visualizer.

---

## 2. Environment Design: The MDP

In Reinforcement Learning, we model problems as a **Markov Decision Process**, defined by the tuple $(S, A, P, R, \gamma)$.

### State Space ($S$ - Observations)
The agent does not "see" the raw image of the track. Instead, it receives a 6-dimensional vector:
1.  **5 Raycasts**: Distances to the nearest wall at angles [-60°, -30°, 0°, 30°, 60°] relative to the car's heading. These are normalized to the range $[0, 1]$.
2.  **Magnitude of Velocity**: The current speed of the car, normalized.


### Action Space ($A$)
The agent uses a **MultiDiscrete** action space:
- **Action 0 (Steering)**: {0: Straight, 1: Left, 2: Right}
- **Action 1 (Throttle)**: {0: Idle, 1: Accelerate, 2: Brake}

### Reward Function ($R$)
The reward function is designed to guide the agent toward the goal:
- **Progress Reward**: Small positive reward for every step where speed > 0.
- **Checkpoint Reward**: Significant positive reward for passing a checkpoint in the correct order.
- **Lap Reward**: Large bonus for completing a full lap.
- **Caltrop/Penalty**: Negative reward for staying still or moving extremely slowly.
- **Crash Penalty**: Large negative reward if the car hits a wall (in "Reset" mode).

---

## 3. How the AI Learns: PPO Simplified

Proximal Policy Optimization (PPO) is the "brain" of our AI. Instead of just complex math, think of it as a **Player** and a **Coach** working together.

### The Actor-Critic Team
The AI is actually made of two parts:
1.  **The Actor (The Player)**: This part is behind the wheel. it looks at the rays and decides: "Should I turn left or accelerate?"
2.  **The Critic (The Coach)**: This part watches the player. It doesn't drive, but it predicts the score. It says: "In this position, I expect you'll get a total score of +50."

### Training by Surprise
The AI learns through **surprises**. If the Coach predicts a score of +50, but the Player actually gets a +100 by taking a specific turn, that's a "Positive Surprise" (called an **Advantage**). 
- The Player thinks: "That turn was great! I'll do it more often."
- The Coach thinks: "I under-estimated that spot. I'll update my predictions."

### The "Clipping" Trick (The Secret Sauce)
The biggest problem in AI training is that if the AI finds a good move, it might try to change its entire behavior instantly. This usually breaks the AI.

**PPO uses Clipping**: It limits how much the AI can change at once. It says: "You found a good move, so you can do it *more*, but don't change your driving style by more than 20% in one go." This keeps the training stable and prevents the car from suddenly forgetting how to drive.

### Exploration vs. Certainty
We also give the AI an **Entropy Bonus**. This is basically a "Curiosity" reward. It pays the AI a tiny bit extra just for trying different things. This prevents the car from getting stuck doing the same safe but slow move forever.

---

## 4. Training Strategy

### Vectorized Environments
We use `DummyVecEnv` to run 4 environments in parallel. This allows the agent to collect 4x more data in the same amount of time and stabilizes the gradient updates by averaging across different car positions.

### Wall Mode Curriculum
To help the agent learn, we implemented a **Curriculum Learning** strategy:
1.  **Phase 1 (Easy)**: Walls are "solid." If the car hits a wall, it bounces. This allows the agent to explore the track and learn about checkpoints even if it drives poorly.
2.  **Phase 2 (Strict)**: At a specific step (e.g., 40% into training), the environment switches to "Reset" mode. Now, touching a wall ends the episode. The agent must now refine its lines to avoid crashing.

---

## 5. Summary of Hyperparameters

- **Algorithm**: PPO
- **Policy**: MlpPolicy (Multi-Layer Perceptron)
- **Learning Rate**: $3 \times 10^{-4}$
- **Batch Size**: 64
- **Gamma ($\gamma$)**: 0.99 (Discount factor for future rewards)
- **Gae-lambda**: 0.95 (Smoothing for advantage estimation)
- **Ent-coef**: 0.01 (Entropy coefficient for exploration)
