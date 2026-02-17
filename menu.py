"""
Start Menu
A unified launcher for all project features.

Launch:
    python menu.py
"""

import os
import sys
import subprocess
import math
import time

os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import pygame
import numpy as np

#  Constants

WIDTH, HEIGHT = 900, 600
FPS = 60

# Colors
BG_DARK = (15, 15, 22)
BG_CARD = (25, 28, 38)
BG_CARD_HOVER = (35, 40, 55)
BG_PANEL = (20, 22, 32)
ACCENT_RED = (220, 40, 50)
ACCENT_BLUE = (50, 130, 255)
ACCENT_GREEN = (50, 200, 90)
ACCENT_YELLOW = (255, 200, 50)
ACCENT_PURPLE = (150, 80, 220)
TEXT_WHITE = (230, 230, 235)
TEXT_GRAY = (140, 145, 160)
TEXT_DIM = (80, 85, 100)
BORDER_COLOR = (50, 55, 70)

#  UI Components

class MenuButton:
    def __init__(self, x, y, w, h, icon, title, subtitle, accent_color, action):
        self.rect = pygame.Rect(x, y, w, h)
        self.icon = icon
        self.title = title
        self.subtitle = subtitle
        self.accent = accent_color
        self.action = action
        self.hover = False
        self.hover_anim = 0.0

    def update(self, mouse_pos):
        self.hover = self.rect.collidepoint(mouse_pos)
        target = 1.0 if self.hover else 0.0
        self.hover_anim += (target - self.hover_anim) * 0.15

    def draw(self, surface, fonts):
        bg = tuple(int(BG_CARD[i] + (BG_CARD_HOVER[i] - BG_CARD[i]) * self.hover_anim) for i in range(3))
        grow = int(3 * self.hover_anim)
        draw_rect = self.rect.inflate(grow * 2, grow * 2)
        
        pygame.draw.rect(surface, bg, draw_rect, border_radius=12)
        bar_rect = pygame.Rect(draw_rect.x, draw_rect.y + 8, 4, draw_rect.h - 16)
        pygame.draw.rect(surface, self.accent, bar_rect, border_radius=2)
        
        icon_surf = fonts['icon'].render(self.icon, True, self.accent)
        surface.blit(icon_surf, (draw_rect.x + 20, draw_rect.y + draw_rect.h // 2 - icon_surf.get_height() // 2))
        
        title_surf = fonts['title'].render(self.title, True, TEXT_WHITE)
        surface.blit(title_surf, (draw_rect.x + 70, draw_rect.y + 16))
        
        sub_surf = fonts['sub'].render(self.subtitle, True, TEXT_GRAY)
        surface.blit(sub_surf, (draw_rect.x + 70, draw_rect.y + 44))
        
        border_col = tuple(min(255, self.accent[i] // 3 + int(self.accent[i] // 2 * self.hover_anim)) for i in range(3))
        pygame.draw.rect(surface, border_col, draw_rect, 1, border_radius=12)

    def is_clicked(self, mouse_pos, mouse_click):
        return self.rect.collidepoint(mouse_pos) and mouse_click


class OptionButton:
    def __init__(self, x, y, w, h, label, value, accent=ACCENT_BLUE):
        self.rect = pygame.Rect(x, y, w, h)
        self.label = label
        self.value = value
        self.accent = accent
        self.selected = False
        self.hover = False
        self.hover_anim = 0.0

    def update(self, mouse_pos):
        self.hover = self.rect.collidepoint(mouse_pos)
        target = 1.0 if self.hover else 0.0
        self.hover_anim += (target - self.hover_anim) * 0.15

    def draw(self, surface, font):
        if self.selected:
            bg = tuple(self.accent[i] // 4 for i in range(3))
            border = self.accent
            text_color = TEXT_WHITE
        else:
            bg = tuple(int(BG_CARD[i] + (BG_CARD_HOVER[i] - BG_CARD[i]) * self.hover_anim) for i in range(3))
            border = tuple(int(BORDER_COLOR[i] + (self.accent[i] // 2 - BORDER_COLOR[i]) * self.hover_anim) for i in range(3))
            text_color = TEXT_GRAY
        
        pygame.draw.rect(surface, bg, self.rect, border_radius=8)
        pygame.draw.rect(surface, border, self.rect, 2 if self.selected else 1, border_radius=8)
        
        text_surf = font.render(self.label, True, text_color)
        text_rect = text_surf.get_rect(center=self.rect.center)
        surface.blit(text_surf, text_rect)

    def is_clicked(self, mouse_pos, mouse_click):
        return self.rect.collidepoint(mouse_pos) and mouse_click


class ActionButton:
    def __init__(self, x, y, w, h, label, color):
        self.rect = pygame.Rect(x, y, w, h)
        self.label = label
        self.color = color
        self.hover = False
        self.hover_anim = 0.0

    def update(self, mouse_pos):
        self.hover = self.rect.collidepoint(mouse_pos)
        target = 1.0 if self.hover else 0.0
        self.hover_anim += (target - self.hover_anim) * 0.15

    def draw(self, surface, font):
        brightness = 1.0 + 0.25 * self.hover_anim
        bg = tuple(min(255, int(self.color[i] * brightness)) for i in range(3))
        darker = tuple(self.color[i] // 2 for i in range(3))
        
        pygame.draw.rect(surface, bg, self.rect, border_radius=10)
        
        text_surf = font.render(self.label, True, TEXT_WHITE)
        text_rect = text_surf.get_rect(center=self.rect.center)
        surface.blit(text_surf, text_rect)

    def is_clicked(self, mouse_pos, mouse_click):
        return self.rect.collidepoint(mouse_pos) and mouse_click


class Checkbox:
    def __init__(self, x, y, label, accent=ACCENT_GREEN):
        self.rect = pygame.Rect(x, y, 24, 24)
        self.full_rect = pygame.Rect(x, y, 300, 24)  # Click area
        self.label = label
        self.accent = accent
        self.checked = False
        self.hover = False

    def update(self, mouse_pos):
        self.hover = self.full_rect.collidepoint(mouse_pos)

    def draw(self, surface, font):
        border = self.accent if self.checked else BORDER_COLOR
        bg = tuple(self.accent[i] // 4 for i in range(3)) if self.checked else BG_DARK
        
        pygame.draw.rect(surface, bg, self.rect, border_radius=4)
        pygame.draw.rect(surface, border, self.rect, 2, border_radius=4)
        
        if self.checked:
            cx, cy = self.rect.centerx, self.rect.centery
            pygame.draw.line(surface, self.accent, (cx - 5, cy), (cx - 1, cy + 4), 2)
            pygame.draw.line(surface, self.accent, (cx - 1, cy + 4), (cx + 6, cy - 4), 2)
        
        text_surf = font.render(self.label, True, TEXT_WHITE if self.checked else TEXT_GRAY)
        surface.blit(text_surf, (self.rect.right + 10, self.rect.y + 2))

    def is_clicked(self, mouse_pos, mouse_click):
        return self.full_rect.collidepoint(mouse_pos) and mouse_click


#  Background

class BackgroundParticle:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.x = np.random.randint(0, WIDTH)
        self.y = np.random.randint(0, HEIGHT)
        self.speed = np.random.uniform(0.2, 0.8)
        self.size = np.random.uniform(1, 3)
        self.alpha = np.random.randint(20, 60)
        self.angle = np.random.uniform(0, 2 * math.pi)
    
    def update(self):
        self.x += math.cos(self.angle) * self.speed
        self.y += math.sin(self.angle) * self.speed
        if self.x < -10 or self.x > WIDTH + 10 or self.y < -10 or self.y > HEIGHT + 10:
            self.reset()
    
    def draw(self, surface):
        color = (60, 70, 100, self.alpha)
        surf = pygame.Surface((int(self.size * 2), int(self.size * 2)), pygame.SRCALPHA)
        pygame.draw.circle(surf, color, (int(self.size), int(self.size)), int(self.size))
        surface.blit(surf, (int(self.x - self.size), int(self.y - self.size)))


def draw_background(screen, particles):
    screen.fill(BG_DARK)
    for p in particles:
        p.update()
        p.draw(screen)
    grid_surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    for x in range(0, WIDTH, 60):
        pygame.draw.line(grid_surf, (30, 35, 50, 25), (x, 0), (x, HEIGHT))
    for y in range(0, HEIGHT, 60):
        pygame.draw.line(grid_surf, (30, 35, 50, 25), (0, y), (WIDTH, y))
    screen.blit(grid_surf, (0, 0))

#  Launch Functions

def launch_subprocess(script, args=None):
    pygame.quit()
    cmd = [sys.executable, script]
    if args:
        cmd.extend(args)
    subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)))
    pygame.init()
    return True


#  Training Config Screen

def show_train_config(screen, clock, fonts, particles):   
    wall_opts = []
    opt_y = 210
    opt_w, opt_h = 200, 45
    opt_gap = 15
    total_w = opt_w * 3 + opt_gap * 2
    opt_start_x = WIDTH // 2 - total_w // 2
    
    wall_opts.append(OptionButton(opt_start_x, opt_y, opt_w, opt_h, "Curriculum", "curriculum", ACCENT_BLUE))
    wall_opts.append(OptionButton(opt_start_x + opt_w + opt_gap, opt_y, opt_w, opt_h, "Solid Walls", "solid", ACCENT_GREEN))
    wall_opts.append(OptionButton(opt_start_x + 2 * (opt_w + opt_gap), opt_y, opt_w, opt_h, "Reset on Crash", "reset", ACCENT_RED))
    wall_opts[0].selected = True  # Default
    selected_walls = "curriculum"
    
    # Wall mode descriptions
    wall_descriptions = {
        "curriculum": "Starts with solid walls, switches to reset at 40% of training.",
        "solid": "Car bounces off walls. Forgiving, learns track layout first.",
        "reset": "Episode ends on wall contact. Strict, learns precise lines.",
    }
    
    # ── Steps Options ──
    step_opts = []
    step_values = [("100K", 100000), ("250K", 250000), ("500K", 500000), ("1M", 1000000), ("2M", 2000000), ("Custom", -1)]
    step_y = 340
    step_btn_w = 95
    step_gap = 10
    total_step_w = step_btn_w * len(step_values) + step_gap * (len(step_values) - 1)
    step_start_x = WIDTH // 2 - total_step_w // 2
    
    for i, (label, value) in enumerate(step_values):
        color = ACCENT_PURPLE if label == "Custom" else ACCENT_YELLOW
        btn = OptionButton(step_start_x + i * (step_btn_w + step_gap), step_y, step_btn_w, 40, label, value, color)
        step_opts.append(btn)
    step_opts[2].selected = True  # Default 500K
    selected_steps = 500000
    custom_mode = False
    custom_text = ""
    custom_input_rect = pygame.Rect(WIDTH // 2 - 100, step_y + 50, 200, 35)

    
    # Action Buttons
    btn_w_action = 180
    btn_h_action = 50
    start_btn = ActionButton(WIDTH // 2 - btn_w_action - 15, 500, btn_w_action, btn_h_action, "Start Training", ACCENT_GREEN)
    back_btn = ActionButton(WIDTH // 2 + 15, 500, btn_w_action, btn_h_action, "Back", BORDER_COLOR)
    
    while True:
        mouse_pos = pygame.mouse.get_pos()
        mouse_click = False
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mouse_click = True
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False  # Back to menu
                if custom_mode:
                    if event.key == pygame.K_BACKSPACE:
                        custom_text = custom_text[:-1]
                    elif event.key == pygame.K_RETURN:
                        pass  
                    elif event.unicode.isdigit() and len(custom_text) < 10:
                        custom_text += event.unicode
                    # Update selected_steps from custom text
                    if custom_text:
                        selected_steps = int(custom_text)
                    else:
                        selected_steps = 0
        
        # Update all
        for opt in wall_opts:
            opt.update(mouse_pos)
        for opt in step_opts:
            opt.update(mouse_pos)
        start_btn.update(mouse_pos)
        back_btn.update(mouse_pos)
        
        # Handle clicks - wall mode
        for opt in wall_opts:
            if opt.is_clicked(mouse_pos, mouse_click):
                for o in wall_opts:
                    o.selected = False
                opt.selected = True
                selected_walls = opt.value
        
        # Handle clicks - steps
        for opt in step_opts:
            if opt.is_clicked(mouse_pos, mouse_click):
                for o in step_opts:
                    o.selected = False
                opt.selected = True
                if opt.value == -1:  
                    custom_mode = True
                    if custom_text:
                        selected_steps = int(custom_text)
                    else:
                        selected_steps = 0
                else:
                    custom_mode = False
                    selected_steps = opt.value

        
        # Handle action buttons
        if back_btn.is_clicked(mouse_pos, mouse_click):
            return False
        
        if start_btn.is_clicked(mouse_pos, mouse_click) and selected_steps > 0:
            # Launch training
            args = ["--walls", selected_walls, "--steps", str(selected_steps)]
            return launch_subprocess("train.py", args)
        
        # Draw 
        draw_background(screen, particles)
        
        # Title
        title_surf = fonts['header'].render("TRAIN AI", True, TEXT_WHITE)
        title_rect = title_surf.get_rect(centerx=WIDTH // 2, y=40)
        screen.blit(title_surf, title_rect)
        
        t = pygame.time.get_ticks() / 1000.0
        line_w = 140 + int(20 * math.sin(t * 2))
        line_x = WIDTH // 2 - line_w // 2
        pygame.draw.line(screen, ACCENT_YELLOW, (line_x, 85), (line_x + line_w, 85), 3)
        
        # Subtitle
        sub = fonts['sub'].render("Configure training parameters", True, TEXT_DIM)
        screen.blit(sub, sub.get_rect(centerx=WIDTH // 2, y=95))
        
        # Section: Wall Mode
        section_label = fonts['title'].render("Wall Collision Mode", True, TEXT_WHITE)
        screen.blit(section_label, (opt_start_x, opt_y - 35))
        
        for opt in wall_opts:
            opt.draw(screen, fonts['sub'])
        
        # Description of selected wall mode
        desc = wall_descriptions.get(selected_walls, "")
        desc_surf = fonts['footer'].render(desc, True, TEXT_DIM)
        screen.blit(desc_surf, desc_surf.get_rect(centerx=WIDTH // 2, y=opt_y + opt_h + 10))
        
        # Section: Training Steps
        step_label = fonts['title'].render("Training Steps", True, TEXT_WHITE)
        screen.blit(step_label, (step_start_x, step_y - 35))
        
        for opt in step_opts:
            opt.draw(screen, fonts['sub'])
        
        # Custom input field or steps info
        if custom_mode:
            # Draw text input box
            border_color = ACCENT_PURPLE
            pygame.draw.rect(screen, BG_CARD, custom_input_rect, border_radius=6)
            pygame.draw.rect(screen, border_color, custom_input_rect, 2, border_radius=6)
            
            # Text content with blinking cursor
            display_text = custom_text if custom_text else ""
            cursor = "|" if int(t * 2) % 2 == 0 else ""
            input_surf = fonts['sub'].render(display_text + cursor, True, TEXT_WHITE)
            screen.blit(input_surf, (custom_input_rect.x + 10, custom_input_rect.y + 9))
            
            if not custom_text:
                ph = fonts['footer'].render("Type number of steps...", True, TEXT_DIM)
                screen.blit(ph, (custom_input_rect.x + 10, custom_input_rect.y + 11))
            
            if selected_steps > 0:
                step_str = f"{selected_steps:,} steps  (~{selected_steps * 5 / 500000:.0f} min)"
                step_info = fonts['footer'].render(step_str, True, TEXT_DIM)
                screen.blit(step_info, step_info.get_rect(centerx=WIDTH // 2, y=step_y + 92))
        else:
            # Steps info for presets
            step_str = f"{selected_steps:,} steps  (~{selected_steps * 5 / 500000:.0f} min)"
            step_info = fonts['footer'].render(step_str, True, TEXT_DIM)
            screen.blit(step_info, step_info.get_rect(centerx=WIDTH // 2, y=step_y + 50))
        

        
        # Action buttons
        start_btn.draw(screen, fonts['title'])
        back_btn.draw(screen, fonts['title'])
        
        # Footer hint
        footer = fonts['footer'].render("Training runs in the console.  ESC to go back.", True, TEXT_DIM)
        screen.blit(footer, footer.get_rect(centerx=WIDTH // 2, y=HEIGHT - 30))
        
        pygame.display.flip()
        clock.tick(FPS)


#  Main Menu Loop

def run_menu():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("F1 RL Race Car")
    clock = pygame.time.Clock()
    
    reinit = True
    
    while True:
        if reinit:
            screen = pygame.display.set_mode((WIDTH, HEIGHT))
            pygame.display.set_caption("F1 RL Race Car")
            clock = pygame.time.Clock()
            
            fonts = {
                'header': pygame.font.SysFont("consolas", 40, bold=True),
                'title': pygame.font.SysFont("consolas", 22, bold=True),
                'sub': pygame.font.SysFont("consolas", 15),
                'icon': pygame.font.SysFont("consolas", 30, bold=True),
                'footer': pygame.font.SysFont("consolas", 13),
            }
            
            btn_w, btn_h = 380, 75
            left_x = WIDTH // 2 - btn_w - 15
            right_x = WIDTH // 2 + 15
            row1_y = 200
            row2_y = 300
            
            buttons = [
                MenuButton(left_x, row1_y, btn_w, btn_h, ">>", "Track Editor",
                          "Create or modify race tracks", ACCENT_BLUE, None),
                MenuButton(right_x, row1_y, btn_w, btn_h, "<>", "Play Track",
                          "Drive the track manually", ACCENT_GREEN, None),
                MenuButton(left_x, row2_y, btn_w, btn_h, "##", "Train AI",
                          "Train the RL agent with PPO", ACCENT_YELLOW, None),
                MenuButton(right_x, row2_y, btn_w, btn_h, "AI", "Watch AI",
                          "Watch the trained agent drive", ACCENT_PURPLE, None),
            ]
            
            particles = [BackgroundParticle() for _ in range(40)]
            reinit = False
        
        # Timer
        t = pygame.time.get_ticks() / 1000.0
        
        # Events
        mouse_pos = pygame.mouse.get_pos()
        mouse_click = False
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mouse_click = True
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()
        
        # Update
        for btn in buttons:
            btn.update(mouse_pos)
        
        # Check clicks
        for i, btn in enumerate(buttons):
            if btn.is_clicked(mouse_pos, mouse_click):
                if i == 0:    # Track Editor
                    reinit = launch_subprocess("editor.py")
                elif i == 1:  # Play Track
                    reinit = launch_subprocess("race_car_env.py")
                elif i == 2:  # Train AI
                    result = show_train_config(screen, clock, fonts, particles)
                    if result:  
                        reinit = True
                elif i == 3:  # Watch AI
                    if os.path.exists("models/ppo_racecar.zip"):
                        reinit = launch_subprocess("main.py")
                break
        
        if reinit:
            continue
        
        # Draw 
        draw_background(screen, particles)
        
        # Header
        title_text = fonts['header'].render("F1 RL RACE CAR", True, TEXT_WHITE)
        title_rect = title_text.get_rect(centerx=WIDTH // 2, y=50)
        screen.blit(title_text, title_rect)
        
        # Animated accent line
        line_w = 200 + int(30 * math.sin(t * 2))
        line_x = WIDTH // 2 - line_w // 2
        pygame.draw.line(screen, ACCENT_RED, (line_x, 100), (line_x + line_w, 100), 3)
        
        # Subtitle
        sub_text = fonts['sub'].render("Reinforcement Learning  |  PPO  |  Gymnasium", True, TEXT_DIM)
        sub_rect = sub_text.get_rect(centerx=WIDTH // 2, y=115)
        screen.blit(sub_text, sub_rect)
        
        # Buttons
        for btn in buttons:
            btn.draw(screen, fonts)
        
        # Status indicators
        has_track = os.path.exists("assets/track_map.png")
        has_model = os.path.exists("models/ppo_racecar.zip")
        
        status_y = 420
        track_icon = "+" if has_track else "-"
        track_color = ACCENT_GREEN if has_track else ACCENT_RED
        track_text = "Track: Loaded" if has_track else "Track: Not found"
        status_surf = fonts['sub'].render(f"[{track_icon}] {track_text}", True, track_color)
        screen.blit(status_surf, (WIDTH // 2 - 150, status_y))
        
        model_icon = "+" if has_model else "-"
        model_color = ACCENT_GREEN if has_model else ACCENT_YELLOW
        model_text = "Model: Trained" if has_model else "Model: Not trained"
        status_surf = fonts['sub'].render(f"[{model_icon}] {model_text}", True, model_color)
        screen.blit(status_surf, (WIDTH // 2 - 150, status_y + 22))
        
        # "No model" hint on Watch AI button
        if not has_model:
            hint = fonts['footer'].render("Train a model first!", True, ACCENT_RED)
            hint_rect = hint.get_rect(centerx=buttons[3].rect.centerx, y=buttons[3].rect.bottom + 5)
            screen.blit(hint, hint_rect)
        
        # Footer
        footer = fonts['footer'].render("ESC to quit  |  Built with Pygame + Stable Baselines 3", True, TEXT_DIM)
        footer_rect = footer.get_rect(centerx=WIDTH // 2, y=HEIGHT - 35)
        screen.blit(footer, footer_rect)
        
        pygame.display.flip()
        clock.tick(FPS)


if __name__ == "__main__":
    run_menu()
