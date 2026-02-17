"""
F1 RL Race Car - Visualization Script
Loads a trained PPO model and watches it drive the track.

Usage:
    python main.py                        # Watch the AI drive
    python main.py --model models/ppo_racecar   # Specify model path
    python main.py --laps 5               # Watch N laps then exit
    python main.py --manual               # Manual control (no AI)
"""

import argparse
import os
import sys
import time

os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'

import pygame
import numpy as np
from stable_baselines3 import PPO
from race_car_env import RaceCarEnv


def run_ai(args):
    """Run the trained AI agent on the track."""
    model_path = args.model
    
    # Check model exists
    if not os.path.exists(model_path + ".zip"):
        print(f"ERROR: No trained model found at '{model_path}.zip'")
        print("Train one first with: python train.py --walls curriculum")
        sys.exit(1)
    
    print(f"Loading model from {model_path}.zip ...")
    
    # Create environment with rendering
    env = RaceCarEnv(render_mode="human", reset_on_crash=True)
    model = PPO.load(model_path)
    
    print("Model loaded! Watching AI drive...")
    print("Press Q or close window to quit")
    print("Press R to reset the episode")
    print("Press M to switch to manual control")
    print()
    
    obs, _ = env.reset()
    
    total_laps = 0
    lap_steps = []
    running = True
    manual_mode = False
    
    while running:
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    running = False
                elif event.key == pygame.K_r:
                    obs, _ = env.reset()
                    print("Episode reset!")
                elif event.key == pygame.K_m:
                    manual_mode = not manual_mode
                    mode_str = "MANUAL" if manual_mode else "AI"
                    print(f"Switched to {mode_str} control")
                elif event.key == pygame.K_t:
                    env.reset_on_crash = not env.reset_on_crash
                    mode_str = "RESET ON CRASH" if env.reset_on_crash else "SOLID WALLS"
                    print(f"Collision Mode: {mode_str}")
        
        if not running:
            break
        
        # Get action
        if manual_mode:
            action = np.array([0, 0])
            keys = pygame.key.get_pressed()
            if keys[pygame.K_LEFT]:
                action[0] = 1
            elif keys[pygame.K_RIGHT]:
                action[0] = 2
            if keys[pygame.K_SPACE] or keys[pygame.K_UP]:
                action[1] = 1
            elif keys[pygame.K_DOWN]:
                action[1] = 2
        else:
            action, _ = model.predict(obs, deterministic=True)
        
        obs, reward, terminated, truncated, info = env.step(action)
        
        if terminated or truncated:
            if env.lap_completed:
                total_laps += 1
                lap_steps.append(env.step_count)
                avg_steps = np.mean(lap_steps)
                print(f"  LAP {total_laps} complete! Steps: {env.step_count} | Avg: {avg_steps:.0f}")
                
                if args.laps > 0 and total_laps >= args.laps:
                    print(f"\nCompleted {args.laps} laps! Exiting.")
                    running = False
                    continue
            elif terminated:
                print(f"  Crashed at step {env.step_count}")
            else:
                print(f"  Timeout at step {env.step_count}")
            
            obs, _ = env.reset()
    
    # Final stats
    if lap_steps:
        print(f"\n{'=' * 40}")
        print(f"  SESSION STATS")
        print(f"  Laps Completed: {total_laps}")
        print(f"  Best Lap:       {min(lap_steps)} steps")
        print(f"  Avg Lap:        {np.mean(lap_steps):.0f} steps")
        print(f"  Worst Lap:      {max(lap_steps)} steps")
        print(f"{'=' * 40}")
    
    env.close()


def run_manual():
    """Run manual control mode."""
    env = RaceCarEnv(render_mode="human", reset_on_crash=False)
    obs, _ = env.reset()
    
    print("MANUAL MODE")
    print("Controls: SPACE/UP=Accel, DOWN=Brake, LEFT/RIGHT=Turn")
    print("          T=Toggle Walls, Q=Quit")
    
    running = True
    while running:
        action = np.array([0, 0])
        keys = pygame.key.get_pressed()
        
        if keys[pygame.K_LEFT]:
            action[0] = 1
        elif keys[pygame.K_RIGHT]:
            action[0] = 2
        if keys[pygame.K_SPACE] or keys[pygame.K_UP]:
            action[1] = 1
        elif keys[pygame.K_DOWN]:
            action[1] = 2
        
        obs, reward, terminated, truncated, info = env.step(action)
        
        if terminated:
            if env.lap_completed:
                print(f"LAP COMPLETE in {env.step_count} steps!")
            else:
                print("Crashed! Resetting...")
            obs, _ = env.reset()
        
        if truncated:
            print("Timeout! Resetting...")
            obs, _ = env.reset()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    running = False
                elif event.key == pygame.K_t:
                    env.reset_on_crash = not env.reset_on_crash
                    mode_str = "RESET ON CRASH" if env.reset_on_crash else "SOLID WALLS"
                    print(f"Collision Mode: {mode_str}")
    
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F1 RL Race Car - Watch the AI drive!")
    
    parser.add_argument("--model", type=str, default="models/ppo_racecar",
                        help="Path to trained model (without .zip)")
    
    parser.add_argument("--laps", type=int, default=0,
                        help="Stop after N laps (0 = infinite)")
    
    parser.add_argument("--manual", action="store_true",
                        help="Manual control mode (no AI)")
    
    args = parser.parse_args()
    
    if args.manual:
        run_manual()
    else:
        run_ai(args)
