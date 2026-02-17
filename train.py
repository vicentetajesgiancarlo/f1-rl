"""
Training Script
Uses PPO (Proximal Policy Optimization) from Stable Baselines 3.

Options:
    python train.py --walls solid         # Forgiving: car bounces off walls
    python train.py --walls reset         # Strict: car dies on wall contact  
    python train.py --walls curriculum    # Auto: solid first, then reset
    python train.py --continue            # Resume training from last saved model
    python train.py --steps 500000        # Custom number of training steps
"""

import argparse
import os
import time
import numpy as np

os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'

import pygame
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from race_car_env import RaceCarEnv


# Custom Callbacks

class TrainingLogger(BaseCallback):
    # Logs training progress with useful stats.
    
    def __init__(self, log_interval=5000, verbose=1):
        super().__init__(verbose)
        self.log_interval = log_interval
        self.episode_rewards = []
        self.episode_lengths = []
        self.checkpoints_reached = []
        self.laps_completed = 0
        self.start_time = None
        
    def _on_training_start(self):
        self.start_time = time.time()
        print("\n" + "=" * 60)
        print("  F1 RL TRAINING STARTED")
        print("=" * 60)
        
    def _on_step(self):
        # Collect info from all vectorized envs
        infos = self.locals.get("infos", [])
        
        for i, info in enumerate(infos):
            if "episode" in info:
                self.episode_rewards.append(info["episode"]["r"])
                self.episode_lengths.append(info["episode"]["l"])
        
        # Check for lap completions and checkpoint progress
        if hasattr(self, 'training_env'):
            envs = self.training_env.envs if hasattr(self.training_env, 'envs') else [self.training_env]
            for env in envs:
                actual_env = env.unwrapped if hasattr(env, 'unwrapped') else env
                if hasattr(actual_env, 'lap_completed') and actual_env.lap_completed:
                    self.laps_completed += 1
        
        # Log every N steps
        if self.num_timesteps % self.log_interval == 0 and len(self.episode_rewards) > 0:
            elapsed = time.time() - self.start_time
            fps = self.num_timesteps / elapsed if elapsed > 0 else 0
            
            recent_rewards = self.episode_rewards[-100:]
            recent_lengths = self.episode_lengths[-100:]
            
            avg_reward = np.mean(recent_rewards)
            avg_length = np.mean(recent_lengths)
            max_reward = np.max(recent_rewards)
            
            print(f"\n--- Step {self.num_timesteps:,} | {elapsed:.0f}s | {fps:.0f} FPS ---")
            print(f"  Avg Reward (last 100): {avg_reward:.1f}")
            print(f"  Max Reward (last 100): {max_reward:.1f}")
            print(f"  Avg Episode Length:    {avg_length:.0f}")
            print(f"  Total Episodes:        {len(self.episode_rewards)}")
            print(f"  Laps Completed:        {self.laps_completed}")
            
        return True
    
    def _on_training_end(self):
        elapsed = time.time() - self.start_time
        print("\n" + "=" * 60)
        print("  TRAINING COMPLETE")
        print(f"  Total Time:       {elapsed:.0f}s ({elapsed/60:.1f} min)")
        print(f"  Total Steps:      {self.num_timesteps:,}")
        print(f"  Total Episodes:   {len(self.episode_rewards)}")
        print(f"  Laps Completed:   {self.laps_completed}")
        if self.episode_rewards:
            print(f"  Best Reward:      {max(self.episode_rewards):.1f}")
            print(f"  Final Avg Reward: {np.mean(self.episode_rewards[-100:]):.1f}")
        print("=" * 60)


class CurriculumCallback(BaseCallback):
    # Switches from solid walls to reset-on-crash mid-training.
    
    def __init__(self, switch_at_step, verbose=1):
        super().__init__(verbose)
        self.switch_at_step = switch_at_step
        self.switched = False
        
    def _on_step(self):
        if not self.switched and self.num_timesteps >= self.switch_at_step:
            self.switched = True
            print("\n" + "!" * 60)
            print("  CURRICULUM: Switching to RESET ON CRASH mode!")
            print("  The agent must now learn to avoid walls completely.")
            print("!" * 60 + "\n")
            
            # Switch all envs to reset mode
            envs = self.training_env.envs if hasattr(self.training_env, 'envs') else [self.training_env]
            for env in envs:
                actual_env = env.unwrapped if hasattr(env, 'unwrapped') else env
                if hasattr(actual_env, 'reset_on_crash'):
                    actual_env.reset_on_crash = True
                    
        return True


# Environment Factory

def make_env(reset_on_crash=True):
    # Factory function for creating environments.
    def _init():
        env = RaceCarEnv(render_mode=None, reset_on_crash=reset_on_crash)
        return env
    return _init


# Main Training Function

def train(args):
    # Create directories
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    # Determine wall mode
    if args.walls == "solid":
        reset_on_crash = False
        print("Wall Mode: SOLID (forgiving - car bounces off walls)")
    elif args.walls == "reset":
        reset_on_crash = True
        print("Wall Mode: RESET (strict - car dies on wall contact)")
    else:  # curriculum
        reset_on_crash = False  # Start easy
        print("Wall Mode: CURRICULUM (solid first, then reset)")
    
    # Create vectorized environment 
    n_envs = 4
    print(f"Creating {n_envs} parallel environments...")
    
    # Initialize pygame before creating envs
    pygame.init()
    
    env = DummyVecEnv([make_env(reset_on_crash) for _ in range(n_envs)])
    
    print(f"Observation Space: {env.observation_space}")
    print(f"Action Space:      {env.action_space}")
    
    # Create or load model
    if args.resume and os.path.exists("models/ppo_racecar.zip"):
        print("\nLoading existing model from models/ppo_racecar.zip...")
        model = PPO.load("models/ppo_racecar", env=env, device="auto")
        print("Model loaded! Continuing training...")
    else:
        if args.resume:
            print("\nNo existing model found. Starting fresh training...")
        
        print("\nCreating new PPO model...")
        model = PPO(
            "MlpPolicy",
            env,
            verbose=0,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,       # Encourage exploration
            vf_coef=0.5,
            max_grad_norm=0.5,
            tensorboard_log="logs/",
            device="auto",
        )
    
    callbacks = []
    
    # Training logger
    callbacks.append(TrainingLogger(log_interval=5000))
    
    # Save checkpoints every 50k steps
    callbacks.append(CheckpointCallback(
        save_freq=max(50000 // n_envs, 1),
        save_path="models/checkpoints/",
        name_prefix="ppo_racecar"
    ))
    
    # Curriculum callback (switches at 40% of total steps)
    if args.walls == "curriculum":
        switch_step = int(args.steps * 0.4)
        callbacks.append(CurriculumCallback(switch_at_step=switch_step))
        print(f"Curriculum: Will switch to RESET mode at step {switch_step:,}")
    
    # Train!
    total_steps = args.steps
    print(f"\nTraining for {total_steps:,} steps...")
    print("Press Ctrl+C to stop early (model will be saved)\n")
    
    try:
        model.learn(
            total_timesteps=total_steps,
            callback=callbacks,
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user!")
    
    # Save final model
    model.save("models/ppo_racecar")
    print(f"\nModel saved to models/ppo_racecar.zip")
    
    env.close()
    print("Training complete!")


# Terminal

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the F1 RL Race Car Agent")
    
    parser.add_argument("--walls", type=str, default="curriculum",
                        choices=["solid", "reset", "curriculum"],
                        help="Wall collision mode (default: curriculum)")
    
    parser.add_argument("--steps", type=int, default=500000,
                        help="Total training steps (default: 500,000)")
    
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from last saved model")
    
    args = parser.parse_args()
    train(args)
