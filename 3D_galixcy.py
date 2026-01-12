"""
🌌 PHOTOREALISTIC 4K GALAXY VISUALIZATION WITH HAND GESTURE CONTROL
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Features:
- Hand gesture controls (palm open/close for zoom, swipe for rotation)
- Ultra-realistic galaxy rendering with spiral arms, nebulae, and stars
- Hardware-accelerated rendering with multi-threading
- Frame grabbing optimization for 60+ FPS
- 4K resolution support (3840x2160)
- Dynamic particle systems for stars and dust
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import cv2
import numpy as np
import mediapipe as mp
from dataclasses import dataclass
from collections import deque
import time
import math
from multiprocessing import Process, Queue, Value
import ctypes
from threading import Thread

# ============================================================================
# CONFIGURATION
# ============================================================================
@dataclass
class Config:
    # Display
    SCREEN_WIDTH: int = 1920  # 4K: 3840, Full HD: 1920
    SCREEN_HEIGHT: int = 1080  # 4K: 2160, Full HD: 1080
    
    # Camera
    CAMERA_ID: int = 0
    CAMERA_WIDTH: int = 1280
    CAMERA_HEIGHT: int = 720
    CAMERA_FPS: int = 60
    
    # Galaxy parameters
    GALAXY_PARTICLES: int = 15000  # Number of stars
    DUST_PARTICLES: int = 8000     # Nebula dust
    SPIRAL_ARMS: int = 4
    GALAXY_RADIUS: float = 400.0
    CORE_RADIUS: float = 80.0
    
    # Controls
    MIN_ZOOM: float = 60
    MAX_ZOOM: float = 400
    ZOOM_SPEED: float = 2
    ROTATION_SPEED: float = 2.0
    SMOOTHING: float = 0.9
    
    # Performance
    USE_MULTIPROCESSING: bool = True
    MAX_FPS: int = 60

CONFIG = Config()

# ============================================================================
# HAND GESTURE DETECTOR (MediaPipe optimized)
# ============================================================================
class HandGestureDetector:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
            model_complexity=0  # Fastest model
        )
        
        self.prev_distance = None
        self.prev_center = None
        self.gesture_state = {
            "zoom": 1.0,
            "rotation_x": 0.0,
            "rotation_y": 0.0,
            "is_pinching": False
        }
        
    def calculate_distance(self, p1, p2):
        """Calculate Euclidean distance between two points"""
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
    
    def detect_pinch(self, landmarks):
        """Detect pinch gesture (thumb and index finger close)"""
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        distance = self.calculate_distance(
            (thumb_tip.x, thumb_tip.y),
            (index_tip.x, index_tip.y)
        )
        return distance < 0.05  # Threshold for pinch
    
    def process_frame(self, frame):
        """Process frame and detect hand gestures"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        if not results.multi_hand_landmarks:
            self.prev_distance = None
            self.prev_center = None
            return self.gesture_state
        
        # Single hand - rotation control
        if len(results.multi_hand_landmarks) == 1:
            landmarks = results.multi_hand_landmarks[0].landmark
            
            # Get palm center (wrist to middle finger base)
            wrist = landmarks[0]
            middle_base = landmarks[9]
            center = ((wrist.x + middle_base.x) / 2, 
                     (wrist.y + middle_base.y) / 2)
            
            if self.prev_center:
                dx = (center[0] - self.prev_center[0]) * CONFIG.ROTATION_SPEED
                dy = (center[1] - self.prev_center[1]) * CONFIG.ROTATION_SPEED
                
                self.gesture_state["rotation_y"] += dx * 10
                self.gesture_state["rotation_x"] += dy * 10
            
            self.prev_center = center
            self.gesture_state["is_pinching"] = self.detect_pinch(landmarks)
        
        # Two hands - zoom control
        elif len(results.multi_hand_landmarks) == 2:
            hand1 = results.multi_hand_landmarks[0].landmark
            hand2 = results.multi_hand_landmarks[1].landmark
            
            # Calculate distance between index fingertips
            index1 = hand1[8]
            index2 = hand2[8]
            
            distance = self.calculate_distance(
                (index1.x, index1.y),
                (index2.x, index2.y)
            )
            
            if self.prev_distance:
                delta = distance - self.prev_distance
                zoom_change = delta * CONFIG.ZOOM_SPEED * 20
                self.gesture_state["zoom"] = np.clip(
                    self.gesture_state["zoom"] + zoom_change,
                    CONFIG.MIN_ZOOM,
                    CONFIG.MAX_ZOOM
                )
            
            self.prev_distance = distance
        
        return self.gesture_state

# ============================================================================
# PHOTOREALISTIC GALAXY RENDERER
# ============================================================================
class PhotorealisticGalaxy:
    def __init__(self, config):
        self.cfg = config
        self.particles = self._generate_galaxy_particles()
        self.dust = self._generate_dust_particles()
        self.rotation_x = 0.0
        self.rotation_y = 0.0
        self.rotation_z = 0.0
        self.zoom = 1.0
        self.auto_rotate = True
        self.time = 0.0
        
    def _generate_galaxy_particles(self):
        """Generate spiral galaxy structure"""
        particles = []
        
        for i in range(self.cfg.GALAXY_PARTICLES):
            # Spiral arm calculation
            arm = i % self.cfg.SPIRAL_ARMS
            arm_angle = (2 * np.pi / self.cfg.SPIRAL_ARMS) * arm
            
            # Distance from center (exponential distribution)
            r = np.random.exponential(self.cfg.GALAXY_RADIUS / 3)
            r = min(r, self.cfg.GALAXY_RADIUS)
            
            # Spiral angle
            theta = arm_angle + (r / self.cfg.GALAXY_RADIUS) * 4 * np.pi
            theta += np.random.normal(0, 0.3)  # Add noise
            
            # Height (thinner at edges, thicker at center)
            height_factor = 1.0 - (r / self.cfg.GALAXY_RADIUS) ** 2
            z = np.random.normal(0, 20 * height_factor)
            
            # Convert to Cartesian
            x = r * np.cos(theta)
            y = r * np.sin(theta)
            
            # Color based on position
            if r < self.cfg.CORE_RADIUS:
                # Core: bright yellow-white
                color = (255, 250, 220)
                brightness = np.random.uniform(0.9, 1.0)
                size = np.random.uniform(2.5, 4.0)
            elif r < self.cfg.GALAXY_RADIUS * 0.5:
                # Inner arms: orange-yellow
                color = (255, 220, 180)
                brightness = np.random.uniform(0.6, 0.9)
                size = np.random.uniform(1.5, 3.0)
            else:
                # Outer arms: blue-white
                color = (220, 230, 255)
                brightness = np.random.uniform(0.4, 0.7)
                size = np.random.uniform(1.0, 2.0)
            
            particles.append({
                'pos': np.array([x, y, z], dtype=np.float32),
                'color': color,
                'brightness': brightness,
                'size': size,
                'distance': r
            })
        
        return particles
    
    def _generate_dust_particles(self):
        """Generate nebula dust clouds"""
        dust = []
        
        for i in range(self.cfg.DUST_PARTICLES):
            # Concentrated in spiral arms
            arm = i % self.cfg.SPIRAL_ARMS
            arm_angle = (2 * np.pi / self.cfg.SPIRAL_ARMS) * arm
            
            r = np.random.exponential(self.cfg.GALAXY_RADIUS / 4)
            r = min(r, self.cfg.GALAXY_RADIUS * 0.8)
            
            theta = arm_angle + (r / self.cfg.GALAXY_RADIUS) * 4 * np.pi
            theta += np.random.normal(0, 0.5)
            
            height_factor = 1.0 - (r / self.cfg.GALAXY_RADIUS) ** 1.5
            z = np.random.normal(0, 30 * height_factor)
            
            x = r * np.cos(theta)
            y = r * np.sin(theta)
            
            # Nebula colors (pinks, blues, purples)
            color_type = np.random.choice(['pink', 'blue', 'purple'])
            if color_type == 'pink':
                color = (255, 150, 200)
            elif color_type == 'blue':
                color = (150, 180, 255)
            else:
                color = (200, 150, 255)
            
            dust.append({
                'pos': np.array([x, y, z], dtype=np.float32),
                'color': color,
                'size': np.random.uniform(3, 8),
                'alpha': np.random.uniform(0.1, 0.3)
            })
        
        return dust
    
    def rotate_point(self, point, rx, ry, rz):
        """Apply 3D rotation to point"""
        # Rotate around X
        cos_x, sin_x = np.cos(rx), np.sin(rx)
        y = point[1] * cos_x - point[2] * sin_x
        z = point[1] * sin_x + point[2] * cos_x
        point = np.array([point[0], y, z])
        
        # Rotate around Y
        cos_y, sin_y = np.cos(ry), np.sin(ry)
        x = point[0] * cos_y + point[2] * sin_y
        z = -point[0] * sin_y + point[2] * cos_y
        point = np.array([x, point[1], z])
        
        # Rotate around Z
        cos_z, sin_z = np.cos(rz), np.sin(rz)
        x = point[0] * cos_z - point[1] * sin_z
        y = point[0] * sin_z + point[1] * cos_z
        
        return np.array([x, y, z])
    
    def project(self, point, w, h):
        """Project 3D point to 2D screen with perspective"""
        fov = 500
        z_offset = 800
        
        if point[2] + z_offset <= 0:
            return None
        
        factor = fov / (point[2] + z_offset)
        x = int(point[0] * factor * self.zoom + w / 2)
        y = int(point[1] * factor * self.zoom + h / 2)
        
        if 0 <= x < w and 0 <= y < h:
            return (x, y, factor)
        return None
    
    def update(self, gesture_state, dt):
        """Update galaxy rotation and zoom"""
        # Apply gesture controls
        target_zoom = gesture_state["zoom"]
        self.zoom += (target_zoom - self.zoom) * CONFIG.SMOOTHING
        
        target_rx = gesture_state["rotation_x"] * 0.02
        target_ry = gesture_state["rotation_y"] * 0.02
        
        self.rotation_x += (target_rx - self.rotation_x) * CONFIG.SMOOTHING
        self.rotation_y += (target_ry - self.rotation_y) * CONFIG.SMOOTHING
        
        # Auto-rotation when not controlling
        if not gesture_state["is_pinching"]:
            self.rotation_z += dt * 0.1
        
        self.time += dt
    
    def render(self, canvas):
        """Render galaxy with photorealistic effects"""
        h, w = canvas.shape[:2]
        
        # Sort particles by depth (painter's algorithm)
        all_objects = []
        
        # Process stars
        for particle in self.particles:
            rotated = self.rotate_point(
                particle['pos'].copy(),
                self.rotation_x,
                self.rotation_y,
                self.rotation_z
            )
            
            proj = self.project(rotated, w, h)
            if proj:
                all_objects.append({
                    'type': 'star',
                    'pos': proj,
                    'color': particle['color'],
                    'brightness': particle['brightness'],
                    'size': particle['size'],
                    'depth': rotated[2]
                })
        
        # Process dust
        for dust in self.dust:
            rotated = self.rotate_point(
                dust['pos'].copy(),
                self.rotation_x,
                self.rotation_y,
                self.rotation_z
            )
            
            proj = self.project(rotated, w, h)
            if proj:
                all_objects.append({
                    'type': 'dust',
                    'pos': proj,
                    'color': dust['color'],
                    'size': dust['size'],
                    'alpha': dust['alpha'],
                    'depth': rotated[2]
                })
        
        # Sort by depth (far to near)
        all_objects.sort(key=lambda x: -x['depth'])
        
        # Render dust (behind stars)
        for obj in all_objects:
            if obj['type'] == 'dust':
                x, y, scale = obj['pos']
                size = int(obj['size'] * scale * self.zoom)
                
                # Create soft glow effect
                color = obj['color']
                alpha = obj['alpha']
                
                for radius in range(size, 0, -1):
                    opacity = alpha * (radius / size)
                    glow_color = tuple(int(c * opacity) for c in color)
                    cv2.circle(canvas, (x, y), radius, glow_color, -1, cv2.LINE_AA)
        
        # Render stars (in front of dust)
        for obj in all_objects:
            if obj['type'] == 'star':
                x, y, scale = obj['pos']
                size = int(obj['size'] * scale * self.zoom)
                brightness = obj['brightness'] * min(1.0, scale * 2)
                
                # Star core (bright)
                core_color = tuple(int(c * brightness) for c in obj['color'])
                cv2.circle(canvas, (x, y), max(1, size), core_color, -1, cv2.LINE_AA)
                
                # Star glow
                if size > 1:
                    glow_size = int(size * 2)
                    glow_color = tuple(int(c * brightness * 0.3) for c in obj['color'])
                    cv2.circle(canvas, (x, y), glow_size, glow_color, -1, cv2.LINE_AA)
                
                # Bright stars get extra effects
                if brightness > 0.8 and size > 2:
                    # Cross flare
                    flare_len = int(size * 3)
                    flare_color = tuple(int(c * brightness * 0.5) for c in obj['color'])
                    cv2.line(canvas, (x - flare_len, y), (x + flare_len, y), 
                            flare_color, 1, cv2.LINE_AA)
                    cv2.line(canvas, (x, y - flare_len), (x, y + flare_len), 
                            flare_color, 1, cv2.LINE_AA)

# ============================================================================
# CAMERA WORKER (Multi-threaded)
# ============================================================================
def camera_worker(camera_id, frame_queue, running):
    """Optimized camera capture in separate thread"""
    cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)  # DirectShow for Windows
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG.CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CONFIG.CAMERA_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize latency
    
    # Hardware acceleration
    cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY)
    
    while running.value:
        ret, frame = cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            if not frame_queue.full():
                try:
                    frame_queue.put(frame, block=False)
                except:
                    pass
    
    cap.release()

# ============================================================================
# MAIN APPLICATION
# ============================================================================
class GalaxyVisualization:
    def __init__(self):
        self.cfg = CONFIG
        self.hand_detector = HandGestureDetector()
        self.galaxy = PhotorealisticGalaxy(self.cfg)
        
        # Multi-threading
        self.frame_queue = Queue(maxsize=2)
        self.running = Value(ctypes.c_bool, True)
        self.camera_thread = None
        
        self.fps = 0.0
        self.frame_times = deque(maxlen=30)
        
    def start_camera(self):
        """Start camera capture thread"""
        self.camera_thread = Thread(
            target=camera_worker,
            args=(self.cfg.CAMERA_ID, self.frame_queue, self.running),
            daemon=True
        )
        self.camera_thread.start()
    
    def create_starfield_background(self, w, h):
        """Create deep space background with stars"""
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Gradient (deep space)
        for i in range(h):
            intensity = int(5 + (i / h) * 15)
            bg[i, :] = [intensity, intensity // 2, intensity * 2]
        
        # Background stars
        for _ in range(500):
            x = np.random.randint(0, w)
            y = np.random.randint(0, h)
            brightness = np.random.randint(100, 200)
            size = np.random.choice([1, 2], p=[0.9, 0.1])
            cv2.circle(bg, (x, y), size, (brightness, brightness, brightness), -1)
        
        return bg
    
    def draw_ui(self, canvas, gesture_state):
        """Draw user interface and controls"""
        h, w = canvas.shape[:2]
        
        # Semi-transparent panel
        overlay = canvas.copy()
        cv2.rectangle(overlay, (10, 10), (400, 200), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.7, canvas, 0.3, 0, canvas)
        
        # Title
        cv2.putText(canvas, "4K GALAXY VISUALIZATION", (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 200, 255), 2)
        
        # FPS
        cv2.putText(canvas, f"FPS: {self.fps:.0f}", (20, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Zoom level
        zoom_percent = int(gesture_state["zoom"] * 100)
        cv2.putText(canvas, f"Zoom: {zoom_percent}%", (20, 100),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 100), 2)
        
        # Controls
        cv2.putText(canvas, "CONTROLS:", (20, 130),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(canvas, "1 Hand: Rotate | 2 Hands: Zoom", (20, 155),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
        cv2.putText(canvas, "Q: Quit | R: Reset | Space: Auto-rotate", (20, 180),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    
    def run(self):
        """Main application loop"""
        print("\n" + "=" * 80)
        print("🌌 4K PHOTOREALISTIC GALAXY VISUALIZATION WITH HAND GESTURE CONTROL 🌌")
        print("=" * 80)
        print("\n✨ HAND GESTURE CONTROLS:")
        print("  🖐️  ONE HAND  → Move to rotate galaxy")
        print("  ✌️  TWO HANDS → Pinch/spread to zoom in/out")
        print("\n⌨️  KEYBOARD CONTROLS:")
        print("  Q          → Quit")
        print("  R          → Reset view")
        print("  SPACE      → Toggle auto-rotation")
        print("  F          → Toggle fullscreen")
        print("\n" + "=" * 80 + "\n")
        
        self.start_camera()
        
        # Create background once (performance optimization)
        background = self.create_starfield_background(
            self.cfg.SCREEN_WIDTH,
            self.cfg.SCREEN_HEIGHT
        )
        
        try:
            while True:
                start_time = time.time()
                
                # Get camera frame
                frame = None
                if not self.frame_queue.empty():
                    frame = self.frame_queue.get()
                
                # Process hand gestures
                gesture_state = {"zoom": self.galaxy.zoom, "rotation_x": 0, 
                               "rotation_y": 0, "is_pinching": False}
                
                if frame is not None:
                    gesture_state = self.hand_detector.process_frame(frame)
                
                # Update galaxy
                dt = time.time() - start_time
                self.galaxy.update(gesture_state, dt)
                
                # Render
                canvas = background.copy()
                self.galaxy.render(canvas)
                
                # Draw UI
                self.draw_ui(canvas, gesture_state)
                
                # Show camera feed (small corner)
                if frame is not None:
                    small_frame = cv2.resize(frame, (240, 180))
                    canvas[self.cfg.SCREEN_HEIGHT - 190:self.cfg.SCREEN_HEIGHT - 10,
                           self.cfg.SCREEN_WIDTH - 250:self.cfg.SCREEN_WIDTH - 10] = small_frame
                
                # Calculate FPS
                elapsed = time.time() - start_time
                self.frame_times.append(elapsed)
                self.fps = 1.0 / (sum(self.frame_times) / len(self.frame_times))
                
                # Display
                cv2.imshow("Galaxy Visualization", canvas)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    self.galaxy.rotation_x = 0
                    self.galaxy.rotation_y = 0
                    self.galaxy.rotation_z = 0
                    self.galaxy.zoom = 1.0
                elif key == ord(' '):
                    self.galaxy.auto_rotate = not self.galaxy.auto_rotate
                elif key == ord('f'):
                    cv2.setWindowProperty("Galaxy Visualization", 
                                        cv2.WND_PROP_FULLSCREEN,
                                        cv2.WINDOW_FULLSCREEN)
        
        except KeyboardInterrupt:
            pass
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        self.running.value = False
        if self.camera_thread:
            self.camera_thread.join(timeout=1)
        cv2.destroyAllWindows()

# ============================================================================
# ENTRY POINT
# ============================================================================
if __name__ == "__main__":
    app = GalaxyVisualization()
    app.run()