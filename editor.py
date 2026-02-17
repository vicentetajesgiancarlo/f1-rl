import pygame
import sys
import os
import math
import json

# Constants
WIDTH, HEIGHT = 1200, 800
FPS = 60
BRUSH_SIZE = 30

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (100, 100, 100)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
BLUE = (0, 0, 255)

class TrackEditor:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Race Track Editor")
        self.clock = pygame.time.Clock()
        
        # Track canvas (where we draw the track)
        self.canvas = pygame.Surface((WIDTH, HEIGHT))
        self.canvas.fill(GREEN) # Green = Grass (Wall)
        
        # Overlay for start/finish points
        self.start_pos = None
        self.start_angle = 0
        self.finish_pos = None 
        
        self.running = True
        self.drawing = False
        self.erasing = False
        
        self.brush_size = BRUSH_SIZE

        # Checkpoints
        self.checkpoints = []

    def run(self):
        while self.running:
            self.handle_events()
            self.draw()
            self.clock.tick(FPS)
            
        pygame.quit()
        sys.exit()

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            
            # Mouse inputs for drawing
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1: # Left click
                    if pygame.key.get_pressed()[pygame.K_s]: # Place Start
                        self.start_pos = pygame.mouse.get_pos()
                        print(f"Start Point set at {self.start_pos}")
                    elif pygame.key.get_pressed()[pygame.K_f]: # Place Finish
                        pos = pygame.mouse.get_pos()
                        self.checkpoints.append(pos)
                        print(f"Checkpoint added at {pos}")
                    else:
                        self.drawing = True
                elif event.button == 3: # Right click
                    self.erasing = True
                elif event.button == 4: # Scroll Up
                    self.brush_size = min(100, self.brush_size + 5)
                elif event.button == 5: # Scroll Down
                    self.brush_size = max(5, self.brush_size - 5)

            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    self.drawing = False
                elif event.button == 3:
                    self.erasing = False
            
            # Keyboard inputs
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_s and (pygame.key.get_mods() & pygame.KMOD_CTRL):
                    self.save_track()
                elif event.key == pygame.K_c:
                    self.canvas.fill(GREEN)
                    self.checkpoints = []
                    self.start_pos = None
                    print("Canvas cleared (Reset to Grass)")
                elif event.key == pygame.K_z: # Undo checkpoint
                    if self.checkpoints:
                        self.checkpoints.pop()
                        print("Last checkpoint removed")

        # Continuous drawing
        mouse_pos = pygame.mouse.get_pos()
        if self.drawing:
            # Draw Road (Gray)
            pygame.draw.circle(self.canvas, GRAY, mouse_pos, self.brush_size) 
        elif self.erasing:
            # Erase to Grass (Green)
            pygame.draw.circle(self.canvas, GREEN, mouse_pos, self.brush_size)

    def draw(self):
        self.screen.fill(BLACK)
        
        # Blit the canvas (walls)
        self.screen.blit(self.canvas, (0, 0))
        
        # Draw Start Position
        if self.start_pos:
            pygame.draw.circle(self.screen, GREEN, self.start_pos, 15)
            
        # Draw Checkpoints
        if self.checkpoints:
            if len(self.checkpoints) >= 2:
                pygame.draw.lines(self.screen, BLUE, False, self.checkpoints, 2)
            for i, p in enumerate(self.checkpoints):
                color = RED if i == len(self.checkpoints) - 1 else BLUE
                pygame.draw.circle(self.screen, color, p, 10)

        # Brush cursor
        mouse_pos = pygame.mouse.get_pos()
        pygame.draw.circle(self.screen, GRAY, mouse_pos, self.brush_size, 1)

        # Instructions
        self.draw_text(f"Brush Size: {self.brush_size} | [Left-Click] Draw Road | [Right-Click] Erase | [S + Click] Set Start | [F + Click] Checkpoint | [Ctrl+S] Save", 
                       (10, 10), color=WHITE)
        
        pygame.display.flip()

    def draw_text(self, text, pos, color=WHITE):
        font = pygame.font.SysFont(None, 24)
        img = font.render(text, True, color)
        self.screen.blit(img, pos)

    def save_track(self):
        # Create assets folder if it doesn't exist
        if not os.path.exists("assets"):
            os.makedirs("assets")
            
        # Save the mask/image
        track_surface = self.canvas.copy() 
        pygame.image.save(track_surface, "assets/track_map.png")
        
        # Save metadata
        data = {
            "start_pos": self.start_pos,
            "checkpoints": self.checkpoints,
            "width": WIDTH,
            "height": HEIGHT
        }
        
        with open("assets/track_data.json", "w") as f:
            json.dump(data, f)
            
        print("Track saved to assets/track_map.png and assets/track_data.json")

if __name__ == "__main__":
    editor = TrackEditor()
    editor.run()
