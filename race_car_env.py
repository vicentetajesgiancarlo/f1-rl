import gymnasium as gym
from gymnasium import spaces
import pygame
import numpy as np
import math
import os
import json

class RaceCarEnv(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 60}

    def __init__(self, render_mode=None, reset_on_crash=True):
        super(RaceCarEnv, self).__init__()
        
        self.render_mode = render_mode
        
        # Load Track
        if not os.path.exists("assets/track_map.png") or not os.path.exists("assets/track_data.json"):
            raise FileNotFoundError("Track assets not found. Please run editor.py and save a track first.")
            
        self.track_surface = pygame.image.load("assets/track_map.png")
        # Collision Mask 
        self.track_mask = pygame.mask.from_threshold(self.track_surface, (0, 255, 0), (50, 50, 50))
        self.track_width, self.track_height = self.track_surface.get_size()
        
        with open("assets/track_data.json", "r") as f:
            self.track_data = json.load(f)
            
        self.start_pos = self.track_data.get("start_pos", [100, 100])
        self.checkpoints = self.track_data.get("checkpoints", [])
        self.display_surface = self._create_display_surface() if render_mode == "human" else None
        
        # Car Properties
        self.car_width = 20
        self.car_height = 10
        self.max_speed = 5
        self.min_speed = -2
        self.acceleration = 0.1
        self.steering_angle = 4
        self.friction = 0.05
        
        # Raycast Properties
        self.num_rays = 5
        self.ray_length = 150
        self.ray_spread = 120
        
        # Actions
        # 0: Dirección [0=Straight, 1=Left, 2=Right]
        # 1: Aceleración [0=Idle, 1=Accelerate, 2=Brake]
        self.action_space = spaces.MultiDiscrete([3, 3])
        
        # Observation Space: [Ray1...Ray5, Speed]
        self.observation_space = spaces.Box(low=0, high=1, shape=(self.num_rays + 1,), dtype=np.float32)
        
        self.window = None
        self.clock = None
        
        # Collision Mode
        self.reset_on_crash = reset_on_crash

    def _create_display_surface(self):
        w, h = self.track_width, self.track_height
        
        # Build boolean mask array: True = grass/wall
        mask_arr = np.zeros((h, w), dtype=bool)
        for y in range(h):
            for x in range(w):
                mask_arr[y, x] = bool(self.track_mask.get_at((x, y)))
        
        pixels = np.zeros((h, w, 3), dtype=np.uint8)
        
        grass_dark = np.array([34, 120, 40], dtype=np.uint8)
        grass_light = np.array([42, 140, 48], dtype=np.uint8)
        asphalt = np.array([45, 45, 50], dtype=np.uint8)
        asphalt_light = np.array([55, 55, 60], dtype=np.uint8)
        curb_red = np.array([180, 40, 40], dtype=np.uint8)
        curb_white = np.array([220, 220, 220], dtype=np.uint8)
        
        # Grass with horizontal stripe texture
        row_indices = np.arange(h)
        is_dark_stripe = ((row_indices // 12) % 2 == 0)[:, np.newaxis]
        pixels[mask_arr & is_dark_stripe] = grass_dark
        pixels[mask_arr & ~is_dark_stripe] = grass_light
        pixels[~mask_arr] = asphalt
        
        # Edge detection: find road pixels near grass (curbing)
        road = ~mask_arr
        edge_near = np.zeros_like(road)
        for shift_y, shift_x in [(-2,0),(2,0),(0,-2),(0,2),(-2,-2),(2,2),(-2,2),(2,-2)]:
            shifted = np.roll(np.roll(mask_arr, shift_y, axis=0), shift_x, axis=1)
            edge_near |= shifted
        curb_mask = road & edge_near
        
        wide_near = np.zeros_like(road)
        for shift_y, shift_x in [(-5,0),(5,0),(0,-5),(0,5)]:
            shifted = np.roll(np.roll(mask_arr, shift_y, axis=0), shift_x, axis=1)
            wide_near |= shifted
        pixels[road & wide_near & ~curb_mask] = asphalt_light
        
        # Curbing: red-white diagonal stripes
        yy, xx = np.mgrid[0:h, 0:w]
        stripe = ((xx + yy) // 6) % 2 == 0
        pixels[curb_mask & stripe] = curb_red
        pixels[curb_mask & ~stripe] = curb_white
        
        # Convert to pygame surface 
        display = pygame.surfarray.make_surface(pixels.transpose(1, 0, 2))
        return display

    def _create_car_sprite(self):
        # Detailed top-down car sprite
        w, h = self.car_width, self.car_height
        car = pygame.Surface((w + 4, h + 4), pygame.SRCALPHA)
        
        # Car body colors
        body_color = (220, 30, 30)      # Ferrari color :D
        body_dark = (180, 20, 20)
        windshield = (120, 180, 220)
        wheel_color = (30, 30, 30)
        stripe_color = (255, 255, 255)
        
        cx, cy = (w + 4) // 2, (h + 4) // 2
        
        # Shadow
        shadow_rect = pygame.Rect(3, 3, w, h)
        pygame.draw.rect(car, (0, 0, 0, 60), shadow_rect, border_radius=3)
        
        # Main body
        body_rect = pygame.Rect(2, 2, w, h)
        pygame.draw.rect(car, body_color, body_rect, border_radius=3)
        
        # Darker rear section
        rear_rect = pygame.Rect(2, 2, 5, h)
        pygame.draw.rect(car, body_dark, rear_rect, border_radius=2)
        
        # Front nose 
        nose_points = [(w + 1, cy), (w - 2, 2), (w - 2, h + 1)]
        pygame.draw.polygon(car, body_color, nose_points)
        
        # Windshield
        ws_rect = pygame.Rect(w - 6, 4, 4, h - 4)
        pygame.draw.rect(car, windshield, ws_rect, border_radius=1)
        
        # Racing stripe (center line)
        pygame.draw.line(car, stripe_color, (4, cy), (w, cy), 1)
        
        # Wheels 
        wheel_w, wheel_h = 4, 2
        # Front-left
        pygame.draw.rect(car, wheel_color, (w - 4, 0, wheel_w, wheel_h))
        # Front-right  
        pygame.draw.rect(car, wheel_color, (w - 4, h + 2, wheel_w, wheel_h))
        # Rear-left
        pygame.draw.rect(car, wheel_color, (2, 0, wheel_w, wheel_h))
        # Rear-right
        pygame.draw.rect(car, wheel_color, (2, h + 2, wheel_w, wheel_h))
        
        return car

    def _create_checkered_pattern(self, width, height, cell_size=4):
        # Small flag pattern surface.
        surf = pygame.Surface((width, height), pygame.SRCALPHA)
        for y in range(0, height, cell_size):
            for x in range(0, width, cell_size):
                color = (255, 255, 255) if ((x // cell_size) + (y // cell_size)) % 2 == 0 else (20, 20, 20)
                pygame.draw.rect(surf, color, (x, y, cell_size, cell_size))
        return surf

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.car_pos = list(self.start_pos)
        self.car_angle = 0
        self.car_speed = 0
        self.current_checkpoint = 0
        self.step_count = 0
        self.passed_all_checkpoints = False
        self.lap_completed = False
        self.left_start_zone = False
        
        # Orient car towards first checkpoint
        if self.checkpoints:
             target = self.checkpoints[0]
             dx = target[0] - self.car_pos[0]
             dy = target[1] - self.car_pos[1]
             self.car_angle = math.degrees(math.atan2(-dy, dx))
        
        observation = self._get_obs()
        info = {}
        
        if self.render_mode == "human":
            self.render()
            
        return observation, info

    def step(self, action):
        self.step_count += 1
        
        steering = action[0]
        throttle = action[1]
        
        # 1. Update Physics
        if steering == 1:
            self.car_angle += self.steering_angle
        elif steering == 2:
            self.car_angle -= self.steering_angle
            
        if throttle == 1:
            self.car_speed += self.acceleration
        elif throttle == 2:
            self.car_speed -= self.acceleration
            
        # Friction
        if self.car_speed > 0:
            self.car_speed -= self.friction
        elif self.car_speed < 0:
            self.car_speed += self.friction
            
        self.car_speed = max(min(self.car_speed, self.max_speed), self.min_speed)
        
        # Calculate Forward Movement
        rad_angle = math.radians(self.car_angle)
        dx = math.cos(rad_angle) * self.car_speed
        dy = -math.sin(rad_angle) * self.car_speed
        
        new_x = self.car_pos[0] + dx
        new_y = self.car_pos[1] + dy
        
        # 2. Check Collisions
        crashed = False
        if (new_x < 0 or new_x >= self.track_width or 
            new_y < 0 or new_y >= self.track_height):
            crashed = True
        elif self.track_mask.get_at((int(new_x), int(new_y))):
            crashed = True
            
        terminated = False
        truncated = False
        reward = 0
        
        if crashed:
            if self.reset_on_crash:
                reward = -100
                terminated = True
            else:
                self.car_speed = 0
                reward = -5
        else:
            self.car_pos[0] = new_x
            self.car_pos[1] = new_y
            
            reward += (self.car_speed / self.max_speed) * 0.1
            
            dist_to_start = math.hypot(self.car_pos[0] - self.start_pos[0], self.car_pos[1] - self.start_pos[1])
            if not self.left_start_zone and dist_to_start > 60:
                self.left_start_zone = True
            
            if self.checkpoints and not self.passed_all_checkpoints:
                target_idx = self.current_checkpoint
                if target_idx < len(self.checkpoints):
                    target = self.checkpoints[target_idx]
                    dist = math.hypot(self.car_pos[0] - target[0], self.car_pos[1] - target[1])
                    if dist < 40:
                        self.current_checkpoint += 1
                        reward += 10
                        print(f"Checkpoint {self.current_checkpoint}/{len(self.checkpoints)} reached!")
                        if self.current_checkpoint >= len(self.checkpoints):
                            self.passed_all_checkpoints = True
                            print("All checkpoints passed! Head back to the start/finish line!")
            
            if self.passed_all_checkpoints and self.left_start_zone:
                if dist_to_start < 40:
                    reward += 100
                    self.lap_completed = True
                    terminated = True
                    print(f"LAP COMPLETE! Steps: {self.step_count}")

        reward -= 0.05
        
        if self.step_count > 2000:
            truncated = True
            
        observation = self._get_obs()
        info = {}
        
        if self.render_mode == "human":
            self.render()
            
        return observation, reward, terminated, truncated, info

    def _get_obs(self):
        rays = self.cast_rays()
        normalized_speed = self.car_speed / self.max_speed
        obs = np.array(rays + [normalized_speed], dtype=np.float32)
        return obs

    def _find_safe_start(self, start_pos, max_radius=50):
        def is_safe(x, y):
            if not (0 <= x < self.track_width and 0 <= y < self.track_height):
                return False
            if self.track_mask.get_at((int(x), int(y))):
                return False
            for ddx, ddy in [(10,0), (-10,0), (0,10), (0,-10)]:
                nx, ny = int(x+ddx), int(y+ddy)
                if 0 <= nx < self.track_width and 0 <= ny < self.track_height:
                    if self.track_mask.get_at((nx, ny)):
                        return False
            return True

        if is_safe(start_pos[0], start_pos[1]):
            return list(start_pos)
        
        print(f"Warning: Start position {start_pos} is too close to a wall! Searching...")
        for r in range(1, max_radius, 2):
            for angle in range(0, 360, 10):
                rad = math.radians(angle)
                nx = int(start_pos[0] + math.cos(rad) * r)
                ny = int(start_pos[1] + math.sin(rad) * r)
                if is_safe(nx, ny):
                    print(f"Found safe start position at {nx}, {ny}")
                    return [nx, ny]
        
        print("Error: Could not find safe start position!")
        return list(start_pos)

    def cast_rays(self):
        rays = []
        start_angle = self.car_angle - (self.ray_spread // 2)
        step_angle = self.ray_spread / (self.num_rays - 1)
        
        for i in range(self.num_rays):
            angle = math.radians(start_angle + i * step_angle)
            dist = 0
            for d in range(1, self.ray_length, 4):
                test_x = int(self.car_pos[0] + math.cos(angle) * d)
                test_y = int(self.car_pos[1] - math.sin(angle) * d)
                
                if (test_x < 0 or test_x >= self.track_width or 
                    test_y < 0 or test_y >= self.track_height):
                    dist = d
                    break
                if self.track_mask.get_at((test_x, test_y)):
                    dist = d
                    break
                dist = d
                
            rays.append(dist / self.ray_length)
        return rays

    def check_collision(self):
        int_x, int_y = int(self.car_pos[0]), int(self.car_pos[1])
        if (int_x < 0 or int_x >= self.track_width or 
            int_y < 0 or int_y >= self.track_height):
            return True
        if self.track_mask.get_at((int_x, int_y)):
            return True
        return False

    def render(self):
        if self.window is None:
            pygame.init()
            self.window = pygame.display.set_mode((self.track_width, self.track_height))
            pygame.display.set_caption("F1 RL Race Car")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("consolas", 18)
            self.font_large = pygame.font.SysFont("consolas", 28, bold=True)
            self.car_sprite = self._create_car_sprite()
            self.checkered_flag = self._create_checkered_pattern(24, 24, 4)
            self._pulse_timer = 0
            
        if self.clock is None:
            self.clock = pygame.time.Clock()
        
        self._pulse_timer += 1
            
        # Draw track
        self.window.blit(self.display_surface, (0, 0))
        
        # Draw Checkpoints
        for i, p in enumerate(self.checkpoints):
            if i < self.current_checkpoint:
                # Passed: dim marker
                color = (80, 80, 80)
                pygame.draw.circle(self.window, color, p, 6, 1)
            elif i == self.current_checkpoint and not self.passed_all_checkpoints:
                # Active target: pulsing diamond
                pulse = abs(math.sin(self._pulse_timer * 0.08)) * 0.4 + 0.6
                r = int(12 * pulse)
                # Diamond shape
                diamond = [(p[0], p[1] - r), (p[0] + r, p[1]),
                           (p[0], p[1] + r), (p[0] - r, p[1])]
                pygame.draw.polygon(self.window, (255, 60, 60), diamond)
                pygame.draw.polygon(self.window, (255, 200, 200), diamond, 2)
                # Number label
                num_surf = self.font.render(str(i + 1), True, (255, 255, 255))
                num_rect = num_surf.get_rect(center=p)
                self.window.blit(num_surf, num_rect)
            else:
                # Future: subtle blue diamond
                r = 8
                diamond = [(p[0], p[1] - r), (p[0] + r, p[1]),
                           (p[0], p[1] + r), (p[0] - r, p[1])]
                pygame.draw.polygon(self.window, (40, 80, 180), diamond)
                pygame.draw.polygon(self.window, (100, 140, 220), diamond, 1)
                num_surf = self.font.render(str(i + 1), True, (180, 200, 255))
                num_rect = num_surf.get_rect(center=p)
                self.window.blit(num_surf, num_rect)
        
        # Draw Start/Finish Line 
        sx, sy = int(self.start_pos[0]), int(self.start_pos[1])
        if self.passed_all_checkpoints:
            # Pulsing checkered flag when active
            pulse = abs(math.sin(self._pulse_timer * 0.1)) * 0.3 + 0.7
            scaled_size = int(28 * pulse)
            scaled_flag = pygame.transform.scale(self.checkered_flag, (scaled_size, scaled_size))
            flag_rect = scaled_flag.get_rect(center=(sx, sy))
            # Glow ring
            glow_r = int(20 * pulse)
            glow_surf = pygame.Surface((glow_r * 2, glow_r * 2), pygame.SRCALPHA)
            pygame.draw.circle(glow_surf, (0, 255, 0, 60), (glow_r, glow_r), glow_r)
            self.window.blit(glow_surf, (sx - glow_r, sy - glow_r))
            self.window.blit(scaled_flag, flag_rect)
        else:
            # Static checkered flag
            flag_rect = self.checkered_flag.get_rect(center=(sx, sy))
            self.window.blit(self.checkered_flag, flag_rect)
            pygame.draw.rect(self.window, (200, 200, 200), flag_rect, 1)
            
        # Draw Rays 
        start_angle = self.car_angle - (self.ray_spread // 2)
        step_angle = self.ray_spread / (self.num_rays - 1)
        obs = self._get_obs()
        
        ray_surface = pygame.Surface((self.track_width, self.track_height), pygame.SRCALPHA)
        for i in range(self.num_rays):
            angle = math.radians(start_angle + i * step_angle)
            dist_norm = obs[i]
            ray_dist = dist_norm * self.ray_length
            end_x = int(self.car_pos[0] + math.cos(angle) * ray_dist)
            end_y = int(self.car_pos[1] - math.sin(angle) * ray_dist)
            
            # Color: green (far) → yellow (mid) → red (close)
            if dist_norm > 0.6:
                ray_color = (0, 200, 80, 120)
            elif dist_norm > 0.3:
                ray_color = (220, 200, 0, 140)
            else:
                ray_color = (220, 40, 40, 180)
            
            pygame.draw.line(ray_surface, ray_color, 
                           (int(self.car_pos[0]), int(self.car_pos[1])), (end_x, end_y), 2)
            # Small dot at ray end
            pygame.draw.circle(ray_surface, ray_color, (end_x, end_y), 3)
        
        self.window.blit(ray_surface, (0, 0))
        
        # Draw Car 
        rotated_car = pygame.transform.rotate(self.car_sprite, self.car_angle)
        rect = rotated_car.get_rect(center=(int(self.car_pos[0]), int(self.car_pos[1])))
        self.window.blit(rotated_car, rect)
        
        # Draw HUD 
        self._draw_hud()
            
        pygame.display.flip()
        self.clock.tick(self.metadata["render_fps"])

    def _draw_hud(self):
        # Draw polished HUD panel.
        panel_w, panel_h = 220, 100
        hud_panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
        # Semi-transparent dark background with rounded corners
        pygame.draw.rect(hud_panel, (10, 10, 15, 180), (0, 0, panel_w, panel_h), border_radius=8)
        pygame.draw.rect(hud_panel, (80, 80, 100, 100), (0, 0, panel_w, panel_h), 1, border_radius=8)
        self.window.blit(hud_panel, (8, 8))
        
        x_off, y_off = 16, 14
        
        # Speed bar
        speed_ratio = abs(self.car_speed) / self.max_speed
        bar_w = 140
        bar_h = 10
        # Bar background
        pygame.draw.rect(self.window, (40, 40, 45), (x_off, y_off, bar_w, bar_h), border_radius=3)
        # Bar fill 
        fill_w = int(bar_w * speed_ratio)
        if fill_w > 0:
            if speed_ratio > 0.8:
                bar_color = (255, 80, 80)   # Red at high speed
            elif speed_ratio > 0.5:
                bar_color = (255, 200, 60)   # Yellow at mid
            else:
                bar_color = (60, 180, 255)   # Blue at low
            pygame.draw.rect(self.window, bar_color, (x_off, y_off, fill_w, bar_h), border_radius=3)
        # Speed text
        speed_text = self.font.render(f"{abs(self.car_speed):.1f}", True, (220, 220, 220))
        self.window.blit(speed_text, (x_off + bar_w + 6, y_off - 2))
        
        y_off += 20
        
        # Checkpoint progress
        total_cp = len(self.checkpoints)
        if self.passed_all_checkpoints:
            cp_text = self.font_large.render("FINISH!", True, (80, 255, 80))
        elif self.lap_completed:
            cp_text = self.font_large.render("LAP DONE!", True, (255, 215, 0))
        else:
            cp_text = self.font.render(f"CP {self.current_checkpoint}/{total_cp}", True, (200, 200, 210))
        self.window.blit(cp_text, (x_off, y_off))
        
        y_off += 22
        
        # Wall mode
        if self.reset_on_crash:
            mode_text = self.font.render("Walls: RESET (T)", True, (255, 110, 110))
        else:
            mode_text = self.font.render("Walls: SOLID (T)", True, (110, 255, 110))
        self.window.blit(mode_text, (x_off, y_off))
        
        y_off += 20
        
        # Step counter
        step_text = self.font.render(f"Step: {self.step_count}", True, (140, 140, 150))
        self.window.blit(step_text, (x_off, y_off))

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()

if __name__ == "__main__":
    env = RaceCarEnv(render_mode="human")
    obs, _ = env.reset()
    print("Controls: SPACE/UP=Accel, DOWN=Brake, LEFT/RIGHT=Turn, T=Toggle Wall Mode")
    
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
        
        if env.step_count % 60 == 0:
            print(f"Speed: {env.car_speed:.2f} | CP: {env.current_checkpoint}/{len(env.checkpoints)}")

        if terminated:
            if env.lap_completed:
                print(f"LAP FINISHED in {env.step_count} steps!")
            else:
                print(f"Crashed! Resetting...")
            obs, _ = env.reset()
        
        if truncated:
            print("Timeout! Resetting...")
            obs, _ = env.reset()
            
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_t:
                    env.reset_on_crash = not env.reset_on_crash
                    mode_str = "RESET ON CRASH" if env.reset_on_crash else "SOLID WALLS"
                    print(f"Collision Mode: {mode_str}")

    env.close()
