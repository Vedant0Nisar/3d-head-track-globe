"""
AI-Powered 3D Screen with True Globe Rotation - ULTRA OPTIMIZED
Features: Real 3D globe, hardware acceleration, multiprocessing, zero GPU dependency
"""

import cv2
import numpy as np
import time
from collections import deque
from dataclasses import dataclass
import math
import random
from multiprocessing import Process, Queue, Value
from threading import Thread
import ctypes

# ============================================================================
# CONFIGURATION
# ============================================================================
@dataclass
class Config:
    # Camera
    CAMERA_ID: int = 0
    CAMERA_WIDTH: int = 640
    CAMERA_HEIGHT: int = 480
    CAMERA_FPS: int = 30

    # Display
    SCREEN_WIDTH: int = 1280
    SCREEN_HEIGHT: int = 720

    # 3D
    PARALLAX_STRENGTH: float = 0.35
    ROTATION_SENSITIVITY: float = 2.5
    Z_DEPTH_STRENGTH: float = 0.5
    GLOBE_DETAIL: int = 30  # Latitude/longitude divisions

    # Tracking
    KNOWN_FACE_WIDTH: float = 14.0
    FOCAL_LENGTH: float = 500.0
    SMOOTHING: float = 0.15  # Lower = smoother (0-1)

    # Performance
    MAX_FPS: int = 60
    USE_MULTIPROCESSING: bool = True

CONFIG = Config()

# ============================================================================
# FAST KALMAN FILTER (Optimized)
# ============================================================================
class FastKalman:
    __slots__ = ['est', 'err', 'pv', 'mv']
    
    def __init__(self, pv=1e-4, mv=1e-1):
        self.est = 0.0
        self.err = 1.0
        self.pv = pv
        self.mv = mv
    
    def update(self, m):
        p = self.est
        pe = self.err + self.pv
        k = pe / (pe + self.mv)
        self.est = p + k * (m - p)
        self.err = (1 - k) * pe
        return self.est

class Tracker:
    __slots__ = ['xf', 'yf', 'zf', 'rx', 'ry', 'smooth']
    
    def __init__(self, smooth=0.15):
        self.xf = FastKalman()
        self.yf = FastKalman()
        self.zf = FastKalman()
        self.rx = 0.0
        self.ry = 0.0
        self.smooth = smooth
    
    def update(self, x, y, z):
        sx = self.xf.update(x)
        sy = self.yf.update(y)
        sz = self.zf.update(z)
        
        # Smooth rotation
        self.rx += (x - self.rx) * self.smooth
        self.ry += (y - self.ry) * self.smooth
        
        return sx, sy, sz, self.rx, self.ry

# ============================================================================
# FACE DETECTION (Optimized with frame skipping)
# ============================================================================
class FaceDetector:
    __slots__ = ['fc', 'ec', 'last', 'count', 'skip']
    
    def __init__(self):
        self.fc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.ec = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
        self.last = None
        self.count = 0
        self.skip = 2  # Detect every N frames
    
    def detect(self, frame):
        self.count += 1
        
        # Skip frames for performance
        if self.count % self.skip != 0 and self.last is not None:
            return self.last
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect at lower resolution for speed
        small = cv2.resize(gray, (320, 240))
        faces = self.fc.detectMultiScale(small, 1.2, 4, 0, (40, 40))
        
        if len(faces) == 0:
            return self.last
        
        # Scale back to original
        scale_x = frame.shape[1] / 320
        scale_y = frame.shape[0] / 240
        
        face = max(faces, key=lambda f: f[2] * f[3])
        x = int(face[0] * scale_x)
        y = int(face[1] * scale_y)
        w = int(face[2] * scale_x)
        h = int(face[3] * scale_y)
        
        self.last = {
            "bbox": (x, y, w, h),
            "center": (x + w // 2, y + h // 2),
            "face_width": w
        }
        return self.last

# ============================================================================
# HEAD POSE ESTIMATOR
# ============================================================================
class PoseEstimator:
    __slots__ = ['cfg', 'tracker']
    
    def __init__(self, config):
        self.cfg = config
        self.tracker = Tracker(smooth=config.SMOOTHING)
    
    def estimate(self, face, frame_shape):
        if not face:
            return None
        
        fh, fw = frame_shape[:2]
        cx, cy = face["center"]
        w = face["face_width"]
        
        # Z distance
        z = (self.cfg.KNOWN_FACE_WIDTH * self.cfg.FOCAL_LENGTH) / max(w, 1)
        z = max(30.0, min(z, 150.0))
        
        # X/Y position
        x = ((cx - fw / 2) / (fw / 2)) * 30.0
        y = -((cy - fh / 2) / (fh / 2)) * 20.0
        
        # Update with rotation tracking
        sx, sy, sz, rx, ry = self.tracker.update(x, y, z)
        
        return {"x": sx, "y": sy, "z": sz, "rx": rx, "ry": ry}

# ============================================================================
# 3D MATH UTILITIES (Hardware-accelerated with NumPy)
# ============================================================================
class Math3D:
    @staticmethod
    def rotate_x(points, angle):
        """Rotate points around X axis"""
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rot = np.array([
            [1, 0, 0],
            [0, cos_a, -sin_a],
            [0, sin_a, cos_a]
        ])
        return points @ rot.T
    
    @staticmethod
    def rotate_y(points, angle):
        """Rotate points around Y axis"""
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rot = np.array([
            [cos_a, 0, sin_a],
            [0, 1, 0],
            [-sin_a, 0, cos_a]
        ])
        return points @ rot.T
    
    @staticmethod
    def project(points, w, h, fov=500):
        """Project 3D points to 2D screen"""
        factor = fov / (fov + points[:, 2])
        x = (points[:, 0] * factor + w / 2).astype(np.int32)
        y = (points[:, 1] * factor + h / 2).astype(np.int32)
        return np.column_stack((x, y))

# ============================================================================
# 3D GLOBE OBJECT (Vectorized for speed)
# ============================================================================
class Globe:
    def __init__(self, radius=150, detail=30):
        self.radius = radius
        self.detail = detail
        self.base_vertices = self._generate_sphere()
        self.colors = self._generate_colors()
        self.rotation_x = 0.0
        self.rotation_y = 0.0
    
    def _generate_sphere(self):
        """Generate sphere vertices using NumPy (FAST)"""
        lat_steps = self.detail
        lon_steps = self.detail * 2
        
        lats = np.linspace(-np.pi/2, np.pi/2, lat_steps)
        lons = np.linspace(-np.pi, np.pi, lon_steps)
        
        lat_grid, lon_grid = np.meshgrid(lats, lons)
        
        x = self.radius * np.cos(lat_grid) * np.cos(lon_grid)
        y = self.radius * np.sin(lat_grid)
        z = self.radius * np.cos(lat_grid) * np.sin(lon_grid)
        
        vertices = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
        return vertices
    
    # def _generate_colors(self):
    #     """Generate colors for vertices"""
    #     n = len(self.base_vertices)
    #     colors = np.zeros((n, 3), dtype=np.uint8)
        
    #     # Color based on latitude (y coordinate)
    #     y_norm = (self.base_vertices[:, 1] + self.radius) / (2 * self.radius)
        
    #     # Blue to green to yellow gradient
    #     colors[:, 0] = (100 + y_norm * 155).astype(np.uint8)  # B
    #     colors[:, 1] = (150 + y_norm * 105).astype(np.uint8)  # G
    #     colors[:, 2] = (200 - y_norm * 100).astype(np.uint8)  # R
        
    #     return colors
    def _generate_colors(self):
        n = len(self.base_vertices)
        colors = np.zeros((n, 3), dtype=np.uint8)

        y = self.base_vertices[:, 1] / self.radius  # normalize

        # Sci-fi gradient:  magenta → cyan → electric blue
        r = (255 * (0.5 + 0.5 * np.sin(3 * y))).astype(np.uint8)
        g = (255 * (0.5 + 0.5 * np.sin(5 * y + 1.5))).astype(np.uint8)
        b = (255 * (0.5 + 0.5 * np.sin(4 * y + 0.8))).astype(np.uint8)

        colors[:, 0] = b  # B
        colors[:, 1] = g  # G
        colors[:, 2] = r  # R

        return colors


    
    def update_rotation(self, head_pos, sensitivity=2.5):
        """Update rotation based on head position"""
        if not head_pos:
            return
        
        # Head movement controls rotation
        target_y = -head_pos["rx"] * 0.05 * sensitivity
        target_x = -head_pos["ry"] * 0.05 * sensitivity
        
        # Smooth rotation
        self.rotation_y += (target_y - self.rotation_y) * 0.15
        self.rotation_x += (target_x - self.rotation_x) * 0.15
    
    def render(self, canvas, head_pos):
        """Render globe with current rotation"""
        if not head_pos:
            return
        
        h, w = canvas.shape[:2]
        
        # Apply rotations (VECTORIZED - FAST!)
        vertices = self.base_vertices.copy()
        vertices = Math3D.rotate_y(vertices, self.rotation_y)
        vertices = Math3D.rotate_x(vertices, self.rotation_x)
        
        # Apply parallax offset
        offset_x = -head_pos["x"] * CONFIG.PARALLAX_STRENGTH * 8
        offset_y = -head_pos["y"] * CONFIG.PARALLAX_STRENGTH * 8
        
        # Apply Z-depth scaling
        # z_scale = 1.0 + ((60.0 - head_pos["z"]) / 60.0) * CONFIG.Z_DEPTH_STRENGTH
        # vertices *= z_scale
        
        z_scale = 1.0 + ((60.0 - head_pos["z"]) / 60.0) * CONFIG.Z_DEPTH_STRENGTH
        z_scale = max(1.0, z_scale)  # do NOT let globe shrink smaller than normal
        vertices *= z_scale

        # Translate to center
        vertices[:, 0] -= np.mean(vertices[:, 0])
        vertices[:, 1] -= np.mean(vertices[:, 1])

        
        # Project to 2D
        projected = Math3D.project(vertices, w, h)
        
        # Sort by depth (painter's algorithm)
        depths = vertices[:, 2]
        indices = np.argsort(depths)
        # glow intensifies when rotated or scaled
        glow_strength = int(8 * z_scale)

        # add glow halo (blurred circles)
        # for i in indices[::40]:  # don't glow every point (faster)
        #     x, y = projected[i]
        #     if 0 <= x < w and 0 <= y < h:
        #         cv2.circle(canvas, (x, y), glow_strength, self.colors[i].tolist(), -1)


        for i in indices:
            x, y = projected[i]
            if 0 <= x < w and 0 <= y < h:
                size = max(2, int(2.5 * z_scale))
                base_color = self.colors[i]

                # bright futuristic LED point
                color = (
                    min(255, int(base_color[0] * 1.4)),
                    min(255, int(base_color[1] * 1.4)),
                    min(255, int(base_color[2] * 1.4))
                )

                cv2.circle(canvas, (x, y), size, color, -1, cv2.LINE_AA)

        
        # # Draw points (vectorized where possible)
        # for i in indices:
        #     x, y = projected[i]
        #     if 0 <= x < w and 0 <= y < h:
        #         # Point size based on depth
        #         size = max(1, int(3 * z_scale))
        #         color = tuple(map(int, self.colors[i]))
        #         cv2.circle(canvas, (x, y), size, color, -1, cv2.LINE_AA)

# ============================================================================
# MULTIPLE INTERACTIVE 3D OBJECTS
# ============================================================================
class Shape3D:
    def __init__(self, pos, shape_type, color, size=80):
        self.pos = np.array(pos, dtype=np.float32)
        self.type = shape_type
        self.color = color
        self.size = size
        self.angle = 0.0
        
    def update(self, dt):
        self.angle += dt * 0.5
    
    def render(self, canvas, head_pos):
        if not head_pos:
            return
        
        h, w = canvas.shape[:2]
        
        # Generate vertices based on type
        if self.type == "cube":
            vertices = self._cube_vertices()
        elif self.type == "pyramid":
            vertices = self._pyramid_vertices()
        else:
            vertices = self._octahedron_vertices()
        
        # Rotate
        vertices = Math3D.rotate_y(vertices, self.angle)
        vertices = Math3D.rotate_x(vertices, self.angle * 0.7)
        
        # Position in 3D space
        vertices += self.pos
        
        # Apply head tracking
        offset_x = -head_pos["x"] * CONFIG.PARALLAX_STRENGTH * 10
        offset_y = -head_pos["y"] * CONFIG.PARALLAX_STRENGTH * 10
        z_scale = 1.0 + ((60.0 - head_pos["z"]) / 60.0) * CONFIG.Z_DEPTH_STRENGTH
        
        vertices[:, :2] += [offset_x, offset_y]
        vertices *= z_scale
        
        # Project
        projected = Math3D.project(vertices, w, h, 400)
        
        # Draw edges
        edges = self._get_edges()
        for i, j in edges:
            if (0 <= projected[i, 0] < w and 0 <= projected[i, 1] < h and
                0 <= projected[j, 0] < w and 0 <= projected[j, 1] < h):
                cv2.line(canvas, tuple(projected[i]), tuple(projected[j]), 
                        self.color, 2, cv2.LINE_AA)
    
    def _cube_vertices(self):
        s = self.size
        return np.array([
            [-s, -s, -s], [s, -s, -s], [s, s, -s], [-s, s, -s],
            [-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s]
        ], dtype=np.float32)
    
    def _pyramid_vertices(self):
        s = self.size
        return np.array([
            [-s, -s, -s], [s, -s, -s], [s, -s, s], [-s, -s, s],
            [0, s, 0]
        ], dtype=np.float32)
    
    def _octahedron_vertices(self):
        s = self.size
        return np.array([
            [0, s, 0], [0, -s, 0],
            [s, 0, 0], [-s, 0, 0],
            [0, 0, s], [0, 0, -s]
        ], dtype=np.float32)
    
    def _get_edges(self):
        if self.type == "cube":
            return [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
        elif self.type == "pyramid":
            return [(0,1),(1,2),(2,3),(3,0),(0,4),(1,4),(2,4),(3,4)]
        else:
            return [(0,2),(0,3),(0,4),(0,5),(1,2),(1,3),(1,4),(1,5)]

# ============================================================================
# OPTIMIZED RENDERER
# ============================================================================
class Renderer:
    def __init__(self, config):
        self.cfg = config
        self.globe = Globe(radius=200, detail=config.GLOBE_DETAIL)
        self.shapes = [
            # Shape3D([-350, 0, 250], "cube", (255, 100, 100), 70),      # LEFT
            # Shape3D([350, 0, 250], "pyramid", (100, 255, 100), 70),    # RIGHT
            # Shape3D([0, -250, 300], "octahedron", (100, 100, 255), 80) # TOP MIDDLE (optional)
        ]


        self.time = 0.0
    
    def render(self, head_pos):
        w, h = self.cfg.SCREEN_WIDTH, self.cfg.SCREEN_HEIGHT
        
        # Create canvas with gradient background
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Gradient background
        # for i in range(h):
        #     intensity = int(20 + (i / h) * 40)
        #     canvas[i, :] = [intensity, intensity // 2, intensity * 2]
        # Futuristic gradient background
        # for i in range(h):
        #     t = i / h
        #     r = int(10 + 40 * t)     # dark blue → purple
        #     g = int(20 + 60 * t)
        #     b = int(40 + 150 * t)
        #     canvas[i, :] = (b, g, r)
        for i in range(h):
            fade = int(10 + (i / h) * 15)
            canvas[i, :] = [fade, fade, fade]  # dark grey fade


        # Update and render shapes
        dt = 0.016  # ~60fps
        self.time += dt
        
        # for shape in self.shapes:
        #     shape.update(dt)
        #     shape.render(canvas, head_pos)
        
        # Update and render globe (main attraction)
        self.globe.update_rotation(head_pos, self.cfg.ROTATION_SENSITIVITY)
        self.globe.render(canvas, head_pos)
        
        # Add grid for depth perception
        self._draw_grid(canvas, head_pos)
        
        return canvas
    
    def _draw_grid(self, canvas, head_pos):
        """Draw 3D grid floor"""
        if not head_pos:
            return
        
        h, w = canvas.shape[:2]
        grid_size = 50
        grid_range = 400
        
        offset_x = -head_pos["x"] * CONFIG.PARALLAX_STRENGTH * 5
        offset_y = -head_pos["y"] * CONFIG.PARALLAX_STRENGTH * 5
        
        # Horizontal lines
        for z in range(-grid_range, grid_range + 1, grid_size):
            points = np.array([
                [-grid_range, 200, z],
                [grid_range, 200, z]
            ], dtype=np.float32)
            
            points[:, 0] += offset_x
            points[:, 1] += offset_y
            
            proj = Math3D.project(points, w, h, 400)
            
            if np.all((proj >= 0) & (proj[:, 0] < w) & (proj[:, 1] < h)):
                cv2.line(canvas, tuple(proj[0]), tuple(proj[1]), 
                        (40, 40, 80), 1, cv2.LINE_AA)

    def _draw_starfield(self, canvas):
        h, w = canvas.shape[:2]

        for _ in range(200):  # number of stars
            x = np.random.randint(0, w)
            y = np.random.randint(0, h)
            brightness = np.random.randint(150, 255)
            canvas[y, x] = (brightness, brightness, brightness)



# ============================================================================
# CAMERA WORKER (Multiprocessing)
# ============================================================================
def camera_worker(camera_id, frame_queue, running):
    """Separate process for camera capture"""
    cap = cv2.VideoCapture(camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG.CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CONFIG.CAMERA_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    while running.value:
        ret, frame = cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            if not frame_queue.full():
                frame_queue.put(frame)
    
    cap.release()

# ============================================================================
# MAIN APPLICATION
# ============================================================================
class AI3DScreen:
    def __init__(self):
        self.cfg = CONFIG
        self.detector = FaceDetector()
        self.estimator = PoseEstimator(self.cfg)
        self.renderer = Renderer(self.cfg)
        self.head_pos = None
        self.fps = 0.0
        
        # Multiprocessing
        self.frame_queue = Queue(maxsize=2)
        self.running = Value(ctypes.c_bool, True)
        self.camera_process = None
    
    def start_camera_worker(self):
        """Start camera in separate process"""
        if self.cfg.USE_MULTIPROCESSING:
            self.camera_process = Process(
                target=camera_worker,
                args=(self.cfg.CAMERA_ID, self.frame_queue, self.running)
            )
            self.camera_process.start()
        else:
            self.camera = cv2.VideoCapture(self.cfg.CAMERA_ID)
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.CAMERA_WIDTH)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.CAMERA_HEIGHT)
    
    def run(self):
        self.start_camera_worker()
        
        print("\n" + "=" * 70)
        print("🌍 TRUE 3D GLOBE WITH HEAD TRACKING 🌍")
        print("=" * 70)
        print("\n✨ Move your head to rotate the globe:")
        print("  LEFT/RIGHT  → Globe rotates horizontally")
        print("  UP/DOWN     → Globe rotates vertically")
        print("  CLOSER/FAR  → Globe scales (Z-axis)")
        print("\n🎮 Controls:")
        print("  Q     - Quit")
        print("  R     - Reset rotation")
        print("  +/-   - Rotation sensitivity")
        print("  Z/X   - Z-depth strength")
        print("=" * 70 + "\n")
        
        frame_times = deque(maxlen=30)
        
        try:
            while True:
                start = time.time()
                
                # Get frame
                if self.cfg.USE_MULTIPROCESSING:
                    if not self.frame_queue.empty():
                        frame = self.frame_queue.get()
                    else:
                        continue
                else:
                    ret, frame = self.camera.read()
                    if not ret:
                        break
                    frame = cv2.flip(frame, 1)
                
                # Detect and estimate
                face = self.detector.detect(frame)
                self.head_pos = self.estimator.estimate(face, frame.shape)
                
                # Render 3D scene
                scene = self.renderer.render(self.head_pos)
                
                # Show debug camera in corner
                debug = cv2.resize(frame, (240, 180))
                scene[10:190, 10:250] = debug
                
                # FPS
                ft = time.time() - start
                frame_times.append(ft)
                self.fps = 1.0 / (sum(frame_times) / len(frame_times))
                
                cv2.putText(scene, f"FPS: {self.fps:.0f}", (10, 210),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                if self.head_pos:
                    cv2.putText(scene, f"X:{self.head_pos['x']:+.0f} Y:{self.head_pos['y']:+.0f} Z:{self.head_pos['z']:.0f}", 
                               (10, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                cv2.imshow("3D Globe System", scene)
                
                # Input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    self.renderer.globe.rotation_x = 0
                    self.renderer.globe.rotation_y = 0
                elif key == ord('+') or key == ord('='):
                    self.cfg.ROTATION_SENSITIVITY = min(5.0, self.cfg.ROTATION_SENSITIVITY + 0.5)
                    print(f"Rotation sensitivity: {self.cfg.ROTATION_SENSITIVITY:.1f}")
                elif key == ord('-'):
                    self.cfg.ROTATION_SENSITIVITY = max(0.5, self.cfg.ROTATION_SENSITIVITY - 0.5)
                    print(f"Rotation sensitivity: {self.cfg.ROTATION_SENSITIVITY:.1f}")
                elif key == ord('z'):
                    self.cfg.Z_DEPTH_STRENGTH = min(1.0, self.cfg.Z_DEPTH_STRENGTH + 0.1)
                elif key == ord('x'):
                    self.cfg.Z_DEPTH_STRENGTH = max(0.0, self.cfg.Z_DEPTH_STRENGTH - 0.1)
        
        except KeyboardInterrupt:
            pass
        finally:
            self.cleanup()
    
    def cleanup(self):
        self.running.value = False
        if self.camera_process:
            self.camera_process.join(timeout=1)
            self.camera_process.terminate()
        elif hasattr(self, 'camera'):
            self.camera.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = AI3DScreen()
    app.run()


# """
# AI-Powered 3D Screen with Face Tracking - ULTRA ENHANCED VERSION
# Features: Advanced Z-axis depth, interactive 3D environment, realistic physics, particle effects
# """

# import cv2
# import numpy as np
# import time
# from collections import deque
# from dataclasses import dataclass
# import math
# import random

# # ============================================================================
# # CONFIGURATION
# # ============================================================================
# @dataclass
# class Config:
#     # Camera settings
#     CAMERA_ID: int = 1
#     CAMERA_WIDTH: int = 1280
#     CAMERA_HEIGHT: int = 720
#     CAMERA_FPS: int = 60

#     # Display settings
#     SCREEN_WIDTH: int = 1280
#     SCREEN_HEIGHT: int = 720

#     # 3D effect settings
#     PARALLAX_STRENGTH: float = 0.25
#     DEPTH_LAYERS: int = 8
#     MAX_DEPTH: float = 1000.0
#     Z_DEPTH_STRENGTH: float = 0.4  # How much Z-axis movement affects scale

#     # Head tracking settings
#     KNOWN_FACE_WIDTH: float = 14.0
#     FOCAL_LENGTH: float = 700.0
#     SMOOTHING_WINDOW: int = 5

#     # Performance
#     MAX_FPS: int = 60
#     PARTICLE_COUNT: int = 150

# CONFIG = Config()

# # ============================================================================
# # KALMAN FILTER
# # ============================================================================
# class KalmanFilter:
#     def __init__(self, process_variance=1e-5, measurement_variance=1e-1):
#         self.process_variance = process_variance
#         self.measurement_variance = measurement_variance
#         self.estimate = 0.0
#         self.estimate_error = 1.0

#     def update(self, measurement):
#         prediction = self.estimate
#         prediction_error = self.estimate_error + self.process_variance
#         kalman_gain = prediction_error / (prediction_error + self.measurement_variance)
#         self.estimate = prediction + kalman_gain * (measurement - prediction)
#         self.estimate_error = (1 - kalman_gain) * prediction_error
#         return self.estimate

# class SmoothTracker:
#     def __init__(self, window_size=5):
#         self.x_filter = KalmanFilter()
#         self.y_filter = KalmanFilter()
#         self.z_filter = KalmanFilter()
#         self.history = deque(maxlen=window_size)

#     def update(self, x, y, z):
#         smoothed_x = self.x_filter.update(x)
#         smoothed_y = self.y_filter.update(y)
#         smoothed_z = self.z_filter.update(z)
#         self.history.append((smoothed_x, smoothed_y, smoothed_z))
#         return smoothed_x, smoothed_y, smoothed_z

# # ============================================================================
# # FACE DETECTION
# # ============================================================================
# class FaceDetector:
#     def __init__(self):
#         self.face_cascade = cv2.CascadeClassifier(
#             cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
#         )
#         self.eye_cascade = cv2.CascadeClassifier(
#             cv2.data.haarcascades + "haarcascade_eye.xml"
#         )
#         self.last_face = None

#     def detect(self, frame):
#         gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#         faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

#         if len(faces) == 0:
#             return self.last_face

#         face = max(faces, key=lambda f: f[2] * f[3])
#         x, y, w, h = face

#         face_roi = gray[y:y + h, x:x + w]
#         eyes = self.eye_cascade.detectMultiScale(face_roi, scaleFactor=1.1, minNeighbors=8)

#         eye_positions = []
#         if len(eyes) >= 2:
#             eyes_sorted = sorted(eyes, key=lambda e: e[0])
#             for ex, ey, ew, eh in eyes_sorted[:2]:
#                 eye_positions.append((x + ex + ew // 2, y + ey + eh // 2))

#         result = {
#             "bbox": (x, y, w, h),
#             "center": (x + w // 2, y + h // 2),
#             "eyes": eye_positions,
#             "face_width": w
#         }

#         self.last_face = result
#         return result

# # ============================================================================
# # HEAD POSE ESTIMATOR
# # ============================================================================
# class HeadPoseEstimator:
#     def __init__(self, config):
#         self.config = config
#         self.tracker = SmoothTracker(window_size=config.SMOOTHING_WINDOW)

#     def estimate_distance(self, face_width_pixels):
#         if face_width_pixels == 0:
#             return 60.0
#         distance = (self.config.KNOWN_FACE_WIDTH * self.config.FOCAL_LENGTH) / face_width_pixels
#         return max(30.0, min(distance, 150.0))

#     def estimate_position(self, face_data, frame_shape):
#         if not face_data:
#             return None

#         frame_h, frame_w = frame_shape[:2]
#         center_x, center_y = face_data["center"]
#         face_width = face_data["face_width"]

#         z = self.estimate_distance(face_width)
#         x_norm = (center_x - frame_w / 2) / (frame_w / 2)
#         x = x_norm * 30.0
#         y_norm = (center_y - frame_h / 2) / (frame_h / 2)
#         y = -y_norm * 20.0

#         x_smooth, y_smooth, z_smooth = self.tracker.update(x, y, z)

#         return {"x": x_smooth, "y": y_smooth, "z": z_smooth}

# # ============================================================================
# # PARTICLE SYSTEM
# # ============================================================================
# class Particle:
#     def __init__(self, w, h, depth):
#         self.x = random.uniform(0, w)
#         self.y = random.uniform(0, h)
#         self.z = depth
#         self.base_x = self.x
#         self.base_y = self.y
#         self.size = random.uniform(2, 6)
#         self.speed = random.uniform(0.5, 2.0)
#         self.color = (
#             random.randint(100, 255),
#             random.randint(100, 255),
#             random.randint(150, 255)
#         )
#         self.alpha = random.uniform(0.3, 0.8)

#     def update(self, time_factor):
#         # Gentle floating animation
#         self.y = self.base_y + math.sin(time_factor * self.speed + self.base_x) * 20

# class ParticleSystem:
#     def __init__(self, config):
#         self.particles = []
#         w, h = config.SCREEN_WIDTH, config.SCREEN_HEIGHT
        
#         # Create particles at different depths
#         for i in range(config.PARTICLE_COUNT):
#             depth = (i / config.PARTICLE_COUNT) * config.MAX_DEPTH
#             self.particles.append(Particle(w, h, depth))

#     def update(self, time_factor):
#         for p in self.particles:
#             p.update(time_factor)

#     def render(self, canvas, offsets):
#         for p, (ox, oy, scale) in zip(self.particles, offsets):
#             x = int(p.x + ox)
#             y = int(p.y + oy)
#             size = int(p.size * scale)
            
#             if 0 <= x < canvas.shape[1] and 0 <= y < canvas.shape[0] and size > 0:
#                 # Draw glow effect
#                 cv2.circle(canvas, (x, y), size + 2, (*p.color, int(100 * p.alpha)), -1, cv2.LINE_AA)
#                 cv2.circle(canvas, (x, y), size, (*p.color, int(200 * p.alpha)), -1, cv2.LINE_AA)

# # ============================================================================
# # ADVANCED 3D OBJECTS
# # ============================================================================
# class InteractiveObject:
#     def __init__(self, x, y, depth, obj_type="cube"):
#         self.x = x
#         self.y = y
#         self.depth = depth
#         self.obj_type = obj_type
#         self.rotation = 0
#         self.scale = 1.0
#         self.color = (random.randint(50, 255), random.randint(50, 255), random.randint(50, 255))

#     def update(self, time_factor):
#         self.rotation = (self.rotation + 1) % 360

#     def render(self, canvas, offset_x, offset_y, scale, head_z):
#         x = int(self.x + offset_x)
#         y = int(self.y + offset_y)
        
#         # Z-depth scaling based on head distance
#         z_scale = 1.0 + ((60.0 - head_z) / 60.0) * 0.5
#         final_scale = scale * z_scale * self.scale
        
#         size = int(50 * final_scale)
        
#         if size <= 0 or x < -size or x > canvas.shape[1] + size or y < -size or y > canvas.shape[0] + size:
#             return

#         if self.obj_type == "cube":
#             self._render_cube(canvas, x, y, size)
#         elif self.obj_type == "sphere":
#             self._render_sphere(canvas, x, y, size)
#         elif self.obj_type == "ring":
#             self._render_ring(canvas, x, y, size)

#     def _render_cube(self, canvas, x, y, size):
#         # 3D cube with perspective
#         rad = math.radians(self.rotation)
        
#         # Define cube vertices
#         vertices_3d = [
#             [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
#             [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]
#         ]
        
#         # Rotate around Y axis
#         rotated = []
#         for vx, vy, vz in vertices_3d:
#             rx = vx * math.cos(rad) + vz * math.sin(rad)
#             rz = -vx * math.sin(rad) + vz * math.cos(rad)
            
#             # Project to 2D
#             scale_factor = size / 2
#             px = int(x + rx * scale_factor)
#             py = int(y + vy * scale_factor)
#             rotated.append((px, py))
        
#         # Draw edges
#         edges = [(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4), (0,4), (1,5), (2,6), (3,7)]
#         for i, j in edges:
#             cv2.line(canvas, rotated[i], rotated[j], self.color, 2, cv2.LINE_AA)

#     def _render_sphere(self, canvas, x, y, size):
#         # Gradient sphere with lighting
#         cv2.circle(canvas, (x, y), size, self.color, -1, cv2.LINE_AA)
        
#         # Highlight
#         light_x = x - size // 3
#         light_y = y - size // 3
#         highlight_color = tuple(min(c + 100, 255) for c in self.color)
#         cv2.circle(canvas, (light_x, light_y), size // 3, highlight_color, -1, cv2.LINE_AA)

#     def _render_ring(self, canvas, x, y, size):
#         # Rotating ring
#         rad = math.radians(self.rotation)
        
#         # Draw ellipse with rotation
#         axes = (size, int(size * abs(math.sin(rad))))
#         cv2.ellipse(canvas, (x, y), axes, 0, 0, 360, self.color, 3, cv2.LINE_AA)
#         cv2.ellipse(canvas, (x, y), (axes[0] - 5, max(1, axes[1] - 5)), 0, 0, 360, self.color, 2, cv2.LINE_AA)

# # ============================================================================
# # PARALLAX ENGINE
# # ============================================================================
# class ParallaxEngine:
#     def __init__(self, config):
#         self.config = config
#         self.layers = []
#         self.initialize_layers()

#     def initialize_layers(self):
#         for i in range(self.config.DEPTH_LAYERS):
#             depth_ratio = i / max(1, self.config.DEPTH_LAYERS - 1)
#             depth = depth_ratio * self.config.MAX_DEPTH
#             self.layers.append({"depth": depth})

#     def calculate_parallax(self, head_position):
#         if not head_position:
#             return [(0, 0, 1.0) for _ in self.layers]

#         x, y, z = head_position["x"], head_position["y"], head_position["z"]
        
#         # Enhanced Z-axis depth perception
#         z_factor = ((z - 30.0) / 120.0) - 0.5  # -0.5 to 0.5 range
        
#         results = []
#         for layer in self.layers:
#             depth_factor = layer["depth"] / self.config.MAX_DEPTH
            
#             # X/Y parallax with enhanced depth
#             offset_x = -x * depth_factor * self.config.PARALLAX_STRENGTH * 15
#             offset_y = -y * depth_factor * self.config.PARALLAX_STRENGTH * 15
            
#             # Z-axis scaling (closer = bigger, farther = smaller)
#             z_scale_effect = 1.0 + (z_factor * self.config.Z_DEPTH_STRENGTH * depth_factor * 2)
            
#             # Stronger effect for foreground layers
#             layer_scale = z_scale_effect * (1.0 + depth_factor * 0.3)
            
#             results.append((int(offset_x), int(offset_y), max(0.3, min(2.0, layer_scale))))
        
#         return results

# # ============================================================================
# # ADVANCED RENDERER
# # ============================================================================
# class AdvancedRenderer:
#     def __init__(self, config):
#         self.config = config
#         self.content_layers = []
#         self.objects = []
#         self.particle_system = ParticleSystem(config)
#         self.time = 0
#         self.create_content()

#     def create_content(self):
#         w, h = self.config.SCREEN_WIDTH, self.config.SCREEN_HEIGHT
        
#         # Layer 0: Deep space background with stars
#         bg = np.zeros((h, w, 3), dtype=np.uint8)
#         bg[:] = (5, 5, 15)  # Deep blue
        
#         # Add stars
#         for _ in range(200):
#             x, y = random.randint(0, w-1), random.randint(0, h-1)
#             brightness = random.randint(100, 255)
#             cv2.circle(bg, (x, y), 1, (brightness, brightness, brightness), -1)
        
#         self.content_layers.append(bg)
        
#         # Create 3D objects at different depths
#         for i in range(1, self.config.DEPTH_LAYERS):
#             depth_ratio = i / (self.config.DEPTH_LAYERS - 1)
#             depth = depth_ratio * self.config.MAX_DEPTH
            
#             layer_objects = []
            
#             # Add multiple objects per layer
#             num_objects = 3 + i
#             for j in range(num_objects):
#                 x = w * (j + 1) / (num_objects + 1)
#                 y = h * (0.3 + (i * 0.1)) + random.uniform(-50, 50)
                
#                 obj_types = ["cube", "sphere", "ring"]
#                 obj = InteractiveObject(x, y, depth, random.choice(obj_types))
#                 layer_objects.append(obj)
            
#             self.objects.append(layer_objects)

#     def render(self, offsets, head_position):
#         w, h = self.config.SCREEN_WIDTH, self.config.SCREEN_HEIGHT
#         canvas = np.zeros((h, w, 4), dtype=np.uint8)
        
#         self.time += 0.05
        
#         # Render background
#         canvas[:, :, :3] = self.content_layers[0]
#         canvas[:, :, 3] = 255
        
#         # Render particles
#         self.particle_system.update(self.time)
#         self.particle_system.render(canvas, offsets)
        
#         # Render 3D objects
#         head_z = head_position["z"] if head_position else 60.0
        
#         for layer_idx, layer_objects in enumerate(self.objects):
#             if layer_idx + 1 < len(offsets):
#                 ox, oy, scale = offsets[layer_idx + 1]
                
#                 for obj in layer_objects:
#                     obj.update(self.time)
#                     obj.render(canvas, ox, oy, scale, head_z)
        
#         # Add HUD overlay
#         self._render_hud(canvas, head_position)
        
#         return canvas[:, :, :3]

#     def _render_hud(self, canvas, head_position):
#         """Render heads-up display with depth info"""
#         if not head_position:
#             return
        
#         h, w = canvas.shape[:2]
        
#         # Depth indicator bar
#         bar_x, bar_y = 20, h - 100
#         bar_w, bar_h = 200, 30
        
#         # Background
#         cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (40, 40, 60, 200), -1)
#         cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (100, 100, 120, 255), 2)
        
#         # Depth fill
#         z = head_position["z"]
#         z_norm = (z - 30.0) / 120.0
#         fill_w = int(bar_w * (1.0 - z_norm))
        
#         color = (
#             int(255 * z_norm),
#             int(255 * (1 - z_norm)),
#             100
#         )
#         cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), (*color, 255), -1)
        
#         # Text
#         # cv2.putText(canvas, f"DEPTH: {z:.1f}cm", (bar_x + 5, bar_y - 10),
#         #             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255, 255), 2)
        
        
#         safe_canvas = canvas.copy()
#         cv2.putText(
#             safe_canvas,
#             f"DEPTH: {z:.1f}cm",
#             (bar_x + 5, bar_y - 10),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             0.6,
#             (255, 255, 255),   # BGR ONLY
#             2
#         )
#         canvas = safe_canvas

                
        
        
        
        
#         # Position indicator (top-right)
#         info_x = w - 250
#         info_y = 30
        
#         info_lines = [
#             f"X: {head_position['x']:+.1f}cm",
#             f"Y: {head_position['y']:+.1f}cm",
#             f"Z: {head_position['z']:.1f}cm"
#         ]
        
#         for i, line in enumerate(info_lines):
#             # cv2.putText(canvas, line, (info_x, info_y + i * 30),
#             #            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255, 255), 2)
            
            
            
#             safe_canvas = canvas.copy()
#             cv2.putText(
#                 safe_canvas,
#                 line,
#                 (info_x, info_y + i * 30),
#                 cv2.FONT_HERSHEY_SIMPLEX,
#                 0.7,
#                 (0, 255, 255),   # remove alpha
#                 2
#             )
#             canvas = safe_canvas


# # ============================================================================
# # MAIN APPLICATION
# # ============================================================================
# class AI3DScreen:
#     def __init__(self):
#         self.config = CONFIG
#         self.running = False
#         self.face_detector = FaceDetector()
#         self.pose_estimator = HeadPoseEstimator(self.config)
#         self.parallax_engine = ParallaxEngine(self.config)
#         self.renderer = AdvancedRenderer(self.config)
#         self.camera = None
#         self.current_head_position = None
#         self.fps = 0.0

#     def initialize_camera(self):
#         self.camera = cv2.VideoCapture(self.config.CAMERA_ID)
#         self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.CAMERA_WIDTH)
#         self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.CAMERA_HEIGHT)
#         self.camera.set(cv2.CAP_PROP_FPS, self.config.CAMERA_FPS)

#         if not self.camera.isOpened():
#             raise RuntimeError("Failed to open camera")

#         print(f"Camera: {int(self.camera.get(3))}x{int(self.camera.get(4))} @ {int(self.camera.get(5) or 30)}fps")

#     def run(self):
#         self.running = True
#         self.initialize_camera()

#         print("\n" + "=" * 70)
#         print("🚀 ULTRA 3D FACE TRACKING SYSTEM 🚀")
#         print("=" * 70)
#         print("\n✨ Controls:")
#         print("  Q       - Quit")
#         print("  D       - Toggle debug")
#         print("  +/-     - Adjust parallax")
#         print("  Z/X     - Adjust Z-axis depth")
#         print("  SPACE   - Reset view")
#         print("\n💫 Move your head in ALL directions (X, Y, Z) for full 3D!")
#         print("   → Move closer/farther for Z-axis depth effect")
#         print("=" * 70 + "\n")

#         show_debug = True
#         frame_times = deque(maxlen=30)

#         try:
#             while self.running:
#                 start_time = time.time()

#                 ret, frame = self.camera.read()
#                 if not ret:
#                     break

#                 frame = cv2.flip(frame, 1)

#                 # Process
#                 face_data = self.face_detector.detect(frame)
#                 head_position = self.pose_estimator.estimate_position(face_data, frame.shape)
#                 self.current_head_position = head_position

#                 # Render
#                 offsets = self.parallax_engine.calculate_parallax(head_position)
#                 scene = self.renderer.render(offsets, head_position)

#                 # Debug overlay
#                 if show_debug and face_data:
#                     debug_frame = frame.copy()
#                     x, y, w, h = face_data["bbox"]
#                     cv2.rectangle(debug_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    
#                     for ex, ey in face_data["eyes"]:
#                         cv2.circle(debug_frame, (ex, ey), 3, (255, 0, 255), -1)
                    
#                     debug_small = cv2.resize(debug_frame, (280, 210))
#                     if scene.shape[0] >= 210 and scene.shape[1] >= 280:
#                         scene[10:220, 10:290] = debug_small

#                 # FPS display
#                 frame_time = time.time() - start_time
#                 frame_times.append(frame_time)
#                 self.fps = 1.0 / (sum(frame_times) / len(frame_times)) if frame_times else 0

#                 # cv2.putText(scene, f"FPS: {self.fps:.1f}", (10, 30),
#                 #            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                
                
                
#                 safe_scene = scene.copy()
#                 cv2.putText(
#                     safe_scene,
#                     f"FPS: {self.fps:.1f}",
#                     (10, 30),
#                     cv2.FONT_HERSHEY_SIMPLEX,
#                     1.0,
#                     (0, 255, 0),   # BGR OK
#                     2
#                 )
#                 scene = safe_scene


#                 cv2.imshow("ULTRA 3D Display", scene)

#                 # Input
#                 key = cv2.waitKey(1) & 0xFF
#                 if key == ord("q"):
#                     break
#                 elif key == ord("d"):
#                     show_debug = not show_debug
#                 elif key == ord("+") or key == ord("="):
#                     self.config.PARALLAX_STRENGTH = min(1.0, self.config.PARALLAX_STRENGTH + 0.05)
#                     print(f"Parallax: {self.config.PARALLAX_STRENGTH:.2f}")
#                 elif key == ord("-"):
#                     self.config.PARALLAX_STRENGTH = max(0.0, self.config.PARALLAX_STRENGTH - 0.05)
#                     print(f"Parallax: {self.config.PARALLAX_STRENGTH:.2f}")
#                 elif key == ord("z"):
#                     self.config.Z_DEPTH_STRENGTH = min(1.0, self.config.Z_DEPTH_STRENGTH + 0.1)
#                     print(f"Z-Depth: {self.config.Z_DEPTH_STRENGTH:.2f}")
#                 elif key == ord("x"):
#                     self.config.Z_DEPTH_STRENGTH = max(0.0, self.config.Z_DEPTH_STRENGTH - 0.1)
#                     print(f"Z-Depth: {self.config.Z_DEPTH_STRENGTH:.2f}")
#                 elif key == ord(" "):
#                     self.config.PARALLAX_STRENGTH = 0.25
#                     self.config.Z_DEPTH_STRENGTH = 0.4
#                     print("View reset!")

#                 # Frame limiting
#                 target_time = 1.0 / self.config.MAX_FPS
#                 sleep_time = target_time - frame_time
#                 if sleep_time > 0:
#                     time.sleep(sleep_time)

#         except KeyboardInterrupt:
#             print("\n🛑 Shutting down...")
#         finally:
#             self.cleanup()

#     def cleanup(self):
#         if self.camera:
#             self.camera.release()
#         cv2.destroyAllWindows()
#         print("✅ Cleanup complete")

# if __name__ == "__main__":
#     try:
#         app = AI3DScreen()
#         app.run()
#     except Exception as e:
#         print(f"❌ Error: {e}")
#         import traceback
#         traceback.print_exc()

# # """
# # AI-Powered 3D Screen with Face Tracking - Complete Implementation
# # Features: Haar face detection, head pose estimation, motion parallax, real-time 3D effect
# # """

# # import cv2
# # import numpy as np
# # import time
# # from collections import deque
# # from dataclasses import dataclass
# # import math

# # # ============================================================================#
# # # CONFIGURATION
# # # ============================================================================#
# # @dataclass
# # class Config:
# #     # Camera settings
# #     CAMERA_ID: int = 1
# #     CAMERA_WIDTH: int = 1280
# #     CAMERA_HEIGHT: int = 720
# #     CAMERA_FPS: int = 60

# #     # Face detection settings
# #     DETECTION_CONFIDENCE: float = 0.5
# #     DETECTION_INTERVAL: int = 2  # Run detection every N frames

# #     # Display settings
# #     SCREEN_WIDTH: int = 1280  # keep similar to camera for simpler rendering
# #     SCREEN_HEIGHT: int = 720

# #     # 3D effect settings
# #     PARALLAX_STRENGTH: float = 0.15
# #     DEPTH_LAYERS: int = 3
# #     MAX_DEPTH: float = 800.0  # pixels
 
# #     # Head tracking settings
# #     KNOWN_FACE_WIDTH: float = 14.0  # cm (average human face width)
# #     FOCAL_LENGTH: float = 700.0  # pixels (calibrated value)
# #     SMOOTHING_WINDOW: int = 3

# #     # Performance
# #     MAX_FPS: int = 30
# #     RENDER_SCALE: float = 1.0


# # CONFIG = Config()

# # # ============================================================================#
# # # KALMAN FILTER FOR SMOOTH TRACKING
# # # ============================================================================#
# # class KalmanFilter:
# #     def __init__(self, process_variance=1e-5, measurement_variance=1e-1):
# #         self.process_variance = process_variance
# #         self.measurement_variance = measurement_variance
# #         self.estimate = 0.0
# #         self.estimate_error = 1.0

# #     def update(self, measurement):
# #         prediction = self.estimate
# #         prediction_error = self.estimate_error + self.process_variance
# #         kalman_gain = prediction_error / (prediction_error + self.measurement_variance)
# #         self.estimate = prediction + kalman_gain * (measurement - prediction)
# #         self.estimate_error = (1 - kalman_gain) * prediction_error
# #         return self.estimate


# # class SmoothTracker:
# #     def __init__(self, window_size=5):
# #         self.x_filter = KalmanFilter()
# #         self.y_filter = KalmanFilter()
# #         self.z_filter = KalmanFilter()
# #         self.history = deque(maxlen=window_size)

# #     def update(self, x, y, z):
# #         smoothed_x = self.x_filter.update(x)
# #         smoothed_y = self.y_filter.update(y)
# #         smoothed_z = self.z_filter.update(z)
# #         self.history.append((smoothed_x, smoothed_y, smoothed_z))
# #         return smoothed_x, smoothed_y, smoothed_z

# #     def get_velocity(self):
# #         if len(self.history) < 2:
# #             return 0, 0, 0
# #         prev = self.history[-2]
# #         curr = self.history[-1]
# #         return (curr[0] - prev[0], curr[1] - prev[1], curr[2] - prev[2])


# # # ============================================================================#
# # # FACE DETECTION (Haar Cascade)
# # # ============================================================================#
# # class FaceDetector:
# #     def __init__(self):
# #         self.face_cascade = cv2.CascadeClassifier(
# #             cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
# #         )
# #         self.eye_cascade = cv2.CascadeClassifier(
# #             cv2.data.haarcascades + "haarcascade_eye.xml"
# #         )
# #         self.last_face = None
# #         self.frame_count = 0

# #     def detect(self, frame):
# #         """Detect face and return bounding box and landmarks"""
# #         self.frame_count += 1
# #         gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

# #         faces = self.face_cascade.detectMultiScale(
# #             gray,
# #             scaleFactor=1.1,
# #             minNeighbors=5,
# #             minSize=(80, 80)
# #         )

# #         if len(faces) == 0:
# #             return self.last_face

# #         # Choose largest face
# #         face = max(faces, key=lambda f: f[2] * f[3])
# #         x, y, w, h = face

# #         face_roi = gray[y:y + h, x:x + w]
# #         eyes = self.eye_cascade.detectMultiScale(face_roi, scaleFactor=1.1, minNeighbors=8)

# #         face_center_x = x + w // 2
# #         face_center_y = y + h // 2

# #         eye_positions = []
# #         if len(eyes) >= 2:
# #             eyes_sorted = sorted(eyes, key=lambda e: e[0])
# #             for ex, ey, ew, eh in eyes_sorted[:2]:
# #                 eye_x = x + ex + ew // 2
# #                 eye_y = y + ey + eh // 2
# #                 eye_positions.append((eye_x, eye_y))

# #         result = {
# #             "bbox": (x, y, w, h),
# #             "center": (face_center_x, face_center_y),
# #             "eyes": eye_positions,
# #             "face_width": w
# #         }

# #         self.last_face = result
# #         return result


# # # ============================================================================#
# # # HEAD POSE ESTIMATOR
# # # ============================================================================#
# # class HeadPoseEstimator:
# #     def __init__(self, config):
# #         self.config = config
# #         self.tracker = SmoothTracker(window_size=config.SMOOTHING_WINDOW)

# #     def estimate_distance(self, face_width_pixels):
# #         if face_width_pixels == 0:
# #             return 60.0
# #         distance = (self.config.KNOWN_FACE_WIDTH * self.config.FOCAL_LENGTH) / face_width_pixels
# #         return max(30.0, min(distance, 150.0))

# #     def estimate_position(self, face_data, frame_shape):
# #         if not face_data:
# #             return None

# #         frame_h, frame_w = frame_shape[:2]
# #         center_x, center_y = face_data["center"]
# #         face_width = face_data["face_width"]

# #         z = self.estimate_distance(face_width)

# #         # Normalize to [-1, 1]
# #         x_norm = (center_x - frame_w / 2) / (frame_w / 2)
# #         x = x_norm * 30.0

# #         y_norm = (center_y - frame_h / 2) / (frame_h / 2)
# #         y = -y_norm * 20.0

# #         x_smooth, y_smooth, z_smooth = self.tracker.update(x, y, z)

# #         return {
# #             "x": x_smooth,
# #             "y": y_smooth,
# #             "z": z_smooth,
# #             "raw": (x, y, z)
# #         }


# # # ============================================================================#
# # # PARALLAX ENGINE
# # # ============================================================================#
# # class ParallaxEngine:
# #     def __init__(self, config):
# #         self.config = config
# #         self.layers = []
# #         self.initialize_layers()

# #     def initialize_layers(self):
# #         for i in range(self.config.DEPTH_LAYERS):
# #             # depth_ratio from 0 (farthest) to 1 (closest)
# #             if self.config.DEPTH_LAYERS == 1:
# #                 depth_ratio = 0.0
# #             else:
# #                 depth_ratio = i / (self.config.DEPTH_LAYERS - 1)
# #             depth = depth_ratio * self.config.MAX_DEPTH
# #             layer = {
# #                 "depth": depth,
# #                 "offset": (0, 0),
# #                 "scale": 1.0 + (depth_ratio * 0.1)
# #             }
# #             self.layers.append(layer)


# #     def calculate_parallax(self, head_position):
# #         if not head_position:
# #             return [(0, 0, 1.0) for _ in self.layers]

# #         x, y, z = head_position["x"], head_position["y"], head_position["z"]

# #         # Z-normalization
# #         z_scale = max(0.6, min(1.40, 60.0 / z))  
# #         # Far = smaller, Near = bigger

# #         results = []

# #         for layer in self.layers:
# #             depth_factor = layer["depth"] / self.config.MAX_DEPTH

# #             offset_x = -x * depth_factor * self.config.PARALLAX_STRENGTH * 12
# #             offset_y = -y * depth_factor * self.config.PARALLAX_STRENGTH * 12

# #             # Z-depth effect (foreground moves more)
# #             layer_scale = 1.0 + (z_scale - 1.0) * (depth_factor * 1.8)

# #             results.append((
# #                 int(offset_x),
# #                 int(offset_y),
# #                 float(layer_scale)
# #             ))

# #         return results


# # # ============================================================================#
# # # CONTENT RENDERER
# # # ============================================================================#
# # class ContentRenderer:
# #     def __init__(self, config):
# #         self.config = config
# #         self.content_layers = []
# #         self.create_demo_content()

# #     def create_demo_content(self):
# #         w, h = self.config.SCREEN_WIDTH, self.config.SCREEN_HEIGHT

# #         # Background (BGR)
# #         bg = np.zeros((h, w, 3), dtype=np.uint8)
# #         cv2.rectangle(bg, (0, 0), (w, h), (20, 20, 40), -1)
# #         # grid
# #         for i in range(0, w, 100):
# #             cv2.line(bg, (i, 0), (i, h), (40, 40, 60), 1)
# #         for i in range(0, h, 100):
# #             cv2.line(bg, (0, i), (w, i), (40, 40, 60), 1)
# #         self.content_layers.append(bg)

# #         # Middle layers (RGBA)
# #         for layer_idx in range(1, self.config.DEPTH_LAYERS - 1):
# #             layer = np.zeros((h, w, 4), dtype=np.uint8)
# #             num_circles = 5
# #             for i in range(num_circles):
# #                 cx = int(w * (i + 1) / (num_circles + 1))
# #                 cy = int(h / 2)
# #                 radius = 50 + layer_idx * 20

# #                 # color from HSV then convert to BGR
# #                 hue = int(180 * layer_idx / max(1, self.config.DEPTH_LAYERS))
# #                 color_bgr = cv2.cvtColor(np.uint8([[[hue, 255, 200]]]), cv2.COLOR_HSV2BGR)[0][0]
# #                 b, g, r = int(color_bgr[0]), int(color_bgr[1]), int(color_bgr[2])
# #                 alpha = 200
# #                 cv2.circle(layer, (cx, cy), radius, (int(b), int(g), int(r), alpha), -1)
# #             self.content_layers.append(layer)

# #         # Foreground layer (RGBA) - text on transparent
# #         fg = np.zeros((h, w, 4), dtype=np.uint8)
# #         text = "3D PARALLAX EFFECT"
# #         font = cv2.FONT_HERSHEY_SIMPLEX  # <-- fixed; safe across OpenCV builds
# #         scale = 2.0
# #         thickness = 4
# #         (tx, ty), baseline = cv2.getTextSize(text, font, scale, thickness)
# #         text_x = (w - tx) // 2
# #         text_y = h // 4

# #         # Draw text onto the RGB channels of fg
# #         # putText doesn't accept 4-channel color; draw on first 3 channels and then set alpha
# #         # cv2.putText(fg[:, :, :3], text, (text_x, text_y), font, scale, (0, 255, 255), thickness, cv2.LINE_AA)
        
# #         # Create rod (vertical stick)
# #         rod = np.zeros((h, w, 4), dtype=np.uint8)

# #         rod_w = 40               # thickness of stick
# #         rod_x = w // 2 - rod_w // 2
# #         rod_color = (200, 200, 200, 255)

# #         cv2.rectangle(
# #             rod,
# #             (rod_x, h // 2),
# #             (rod_x + rod_w, h),
# #             rod_color,
# #             -1
# #         )

# #         # Append rod as second layer (behind wallpaper)
# #         self.content_layers.append(rod)

        
# #         bgr_view = fg[:, :, :3].copy()
# #         cv2.putText(bgr_view, text, (text_x, text_y), font, scale, (0,255,255), thickness, cv2.LINE_AA)
# #         fg[:, :, :3] = bgr_view

# #         # Add alpha where text exists: compute text mask by drawing same text onto mask
# #         mask = np.zeros((h, w), dtype=np.uint8)
# #         cv2.putText(mask, text, (text_x, text_y), font, scale, 255, thickness, cv2.LINE_AA)
# #         # Use mask to set alpha channel
# #         fg[:, :, 3] = (mask > 0).astype(np.uint8) * 255

# #         self.content_layers.append(fg)

# #         # If number of layers is less than DEPTH_LAYERS (edge cases), fill with empty layers
# #         while len(self.content_layers) < self.config.DEPTH_LAYERS:
# #             self.content_layers.append(np.zeros((h, w, 4), dtype=np.uint8))

# #     def render(self, offsets):
# #         w, h = self.config.SCREEN_WIDTH, self.config.SCREEN_HEIGHT
# #         output = np.zeros((h, w, 3), dtype=np.float32)  # float for blending

# #         for (layer, (ox, oy, scale)) in zip(self.content_layers, offsets):

# #             # Apply scale
# #             new_w = int(w * scale)
# #             new_h = int(h * scale)
# #             resized = cv2.resize(layer, (new_w, new_h))

# #             # Center compensate for scaling
# #             cx = (new_w - w) // 2
# #             cy = (new_h - h) // 2

# #             # Apply translation
# #             M = np.float32([[1, 0, ox - cx], [0, 1, oy - cy]])

# #             # Apply warp
# #             shifted = cv2.warpAffine(
# #                 resized, M, (w, h),
# #                 borderMode=cv2.BORDER_WRAP if resized.shape[2]==3 else cv2.BORDER_CONSTANT
# #             )

# #             if layer.ndim == 3 and layer.shape[2] == 3:
# #                 shifted = cv2.warpAffine(layer, M, (w, h), borderMode=cv2.BORDER_WRAP)
# #                 # add directly (as float)
# #                 output += shifted.astype(np.float32)
# #             else:
# #                 # RGBA path
# #                 shifted = cv2.warpAffine(layer, M, (w, h), borderMode=cv2.BORDER_CONSTANT)
# #                 # Extract alpha and colors
# #                 alpha = shifted[:, :, 3].astype(np.float32) / 255.0
# #                 colors = shifted[:, :, :3].astype(np.float32)

# #                 # Blend: out = (1-alpha)*out + alpha*colors
# #                 alpha_3 = np.repeat(alpha[:, :, np.newaxis], 3, axis=2)
# #                 output = (1.0 - alpha_3) * output + alpha_3 * colors

# #         # Normalize/clamp final image
# #         output = np.clip(output, 0, 255).astype(np.uint8)
# #         return output


# # # ============================================================================#
# # # MAIN APPLICATION
# # # ============================================================================#
# # class AI3DScreen:
# #     def __init__(self):
# #         self.config = CONFIG
# #         self.running = False
# #         self.face_detector = FaceDetector()
# #         self.pose_estimator = HeadPoseEstimator(self.config)
# #         self.parallax_engine = ParallaxEngine(self.config)
# #         self.renderer = ContentRenderer(self.config)
# #         self.camera = None
# #         self.current_head_position = None
# #         self.fps = 0.0

# #     def initialize_camera(self):
# #         self.camera = cv2.VideoCapture(self.config.CAMERA_ID)
# #         self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.CAMERA_WIDTH)
# #         self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.CAMERA_HEIGHT)
# #         self.camera.set(cv2.CAP_PROP_FPS, self.config.CAMERA_FPS)
# #         # Some OpenCV builds may not support CAP_PROP_BUFFERSIZE; set if available
# #         try:
# #             self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
# #         except Exception:
# #             pass

# #         if not self.camera.isOpened():
# #             raise RuntimeError("Failed to open camera")

# #         w = int(self.camera.get(cv2.CAP_PROP_FRAME_WIDTH))
# #         h = int(self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
# #         fps = int(self.camera.get(cv2.CAP_PROP_FPS) or self.config.CAMERA_FPS)
# #         print(f"Camera initialized: {w}x{h} @ {fps}fps")

# #     def process_frame(self, frame):
# #         face_data = self.face_detector.detect(frame)
# #         head_position = self.pose_estimator.estimate_position(face_data, frame.shape)
# #         return face_data, head_position

# #     def render_3d_scene(self, head_position):
# #         offsets = self.parallax_engine.calculate_parallax(head_position)
# #         output = self.renderer.render(offsets)
# #         return output

# #     def draw_debug_info(self, frame, face_data, head_position):
# #         if face_data:
# #             x, y, w, h = face_data["bbox"]
# #             cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
# #             cx, cy = face_data["center"]
# #             cv2.circle(frame, (cx, cy), 5, (0, 255, 255), -1)
# #             for eye in face_data["eyes"]:
# #                 ex, ey = int(eye[0]), int(eye[1])
# #                 cv2.circle(frame, (ex, ey), 3, (255, 0, 255), -1)

# #         if head_position:
# #             info_text = [
# #                 f"X: {head_position['x']:.1f}cm",
# #                 f"Y: {head_position['y']:.1f}cm",
# #                 f"Z: {head_position['z']:.1f}cm",
# #                 f"FPS: {self.fps:.1f}"
# #             ]
# #             for i, text in enumerate(info_text):
# #                 cv2.putText(frame, text, (10, 30 + i * 30),
# #                             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

# #         return frame

# #     def run(self):
# #         self.running = True
# #         self.initialize_camera()

# #         print("\n" + "=" * 60)
# #         print("AI-Powered 3D Screen System - RUNNING")
# #         print("=" * 60)
# #         print("\nControls:")
# #         print("  Q - Quit")
# #         print("  D - Toggle debug view")
# #         print("  +/- - Adjust parallax strength")
# #         print("\nMove your head to see the 3D effect!")
# #         print("=" * 60 + "\n")

# #         show_debug = True
# #         frame_times = deque(maxlen=30)

# #         try:
# #             while self.running:
# #                 start_time = time.time()

# #                 ret, frame = self.camera.read()
# #                 if not ret:
# #                     print("Failed to capture frame")
# #                     break

# #                 frame = cv2.flip(frame, 1)

# #                 face_data, head_position = self.process_frame(frame)
# #                 self.current_head_position = head_position

# #                 scene = self.render_3d_scene(head_position)

# #                 if show_debug:
# #                     debug_frame = self.draw_debug_info(frame.copy(), face_data, head_position)
# #                     debug_small = cv2.resize(debug_frame, (320, 240))
# #                     # Ensure scene has enough size
# #                     h_scene, w_scene = scene.shape[:2]
# #                     if h_scene >= 240 and w_scene >= 320:
# #                         scene[0:240, 0:320] = debug_small

# #                 cv2.imshow("3D Screen Output", scene)

# #                 # FPS calc
# #                 frame_time = time.time() - start_time
# #                 frame_times.append(frame_time)
# #                 avg_frame_time = sum(frame_times) / len(frame_times) if len(frame_times) else 1.0
# #                 self.fps = 1.0 / avg_frame_time if avg_frame_time > 1e-6 else float("inf")

# #                 key = cv2.waitKey(1) & 0xFF
# #                 if key == ord("q"):
# #                     break
# #                 elif key == ord("d"):
# #                     show_debug = not show_debug
# #                 elif key == ord("+") or key == ord("="):
# #                     self.config.PARALLAX_STRENGTH = min(1.0, self.config.PARALLAX_STRENGTH + 0.05)
# #                     print(f"Parallax strength: {self.config.PARALLAX_STRENGTH:.2f}")
# #                 elif key == ord("-"):
# #                     self.config.PARALLAX_STRENGTH = max(0.0, self.config.PARALLAX_STRENGTH - 0.05)
# #                     print(f"Parallax strength: {self.config.PARALLAX_STRENGTH:.2f}")

# #                 target_frame_time = 1.0 / max(1, self.config.MAX_FPS)
# #                 sleep_time = target_frame_time - frame_time
# #                 if sleep_time > 0:
# #                     time.sleep(sleep_time)

# #         except KeyboardInterrupt:
# #             print("\nShutting down...")

# #         finally:
# #             self.cleanup()

# #     def cleanup(self):
# #         self.running = False
# #         if self.camera:
# #             try:
# #                 self.camera.release()
# #             except Exception:
# #                 pass
# #         cv2.destroyAllWindows()
# #         print("Cleanup complete")


# # # ============================================================================#
# # # ENTRY POINT
# # # ============================================================================#
# # if __name__ == "__main__":
# #     try:
# #         app = AI3DScreen()
# #         app.run()
# #     except Exception as e:
# #         print(f"Error: {e}")
# #         import traceback
# #         traceback.print_exc()



# # # """
# # # AI-Powered 3D Screen with Face Tracking - Complete Implementation
# # # Features: YOLO face detection, head pose estimation, motion parallax, real-time 3D effect
# # # """

# # # import cv2
# # # import numpy as np
# # # import threading
# # # import time
# # # from collections import deque
# # # from dataclasses import dataclass
# # # import math

# # # # ============================================================================
# # # # CONFIGURATION
# # # # ============================================================================
# # # import cv2

# # # # Use a valid font, such as FONT_HERSHEY_SIMPLEX
# # # font = cv2.FONT_HERSHEY_SIMPLEX 

# # # @dataclass
# # # class Config:
# # #     # Camera settings
# # #     CAMERA_ID: int = 0
# # #     CAMERA_WIDTH: int = 1280
# # #     CAMERA_HEIGHT: int = 720
# # #     CAMERA_FPS: int = 60
    
# # #     # Face detection settings
# # #     DETECTION_CONFIDENCE: float = 0.5
# # #     DETECTION_INTERVAL: int = 2  # Run detection every N frames
    
# # #     # Display settings
# # #     SCREEN_WIDTH: int = 1920
# # #     SCREEN_HEIGHT: int = 1080
    
# # #     # 3D effect settings
# # #     PARALLAX_STRENGTH: float = 0.15
# # #     DEPTH_LAYERS: int = 5
# # #     MAX_DEPTH: float = 200.0  # pixels
    
# # #     # Head tracking settings
# # #     KNOWN_FACE_WIDTH: float = 14.0  # cm (average human face width)
# # #     FOCAL_LENGTH: float = 700.0  # pixels (calibrated value)
# # #     SMOOTHING_WINDOW: int = 5
    
# # #     # Performance
# # #     MAX_FPS: int = 60
# # #     RENDER_SCALE: float = 1.0

# # # CONFIG = Config()

# # # # ============================================================================
# # # # KALMAN FILTER FOR SMOOTH TRACKING
# # # # ============================================================================

# # # class KalmanFilter:
# # #     def __init__(self, process_variance=1e-5, measurement_variance=1e-1):
# # #         self.process_variance = process_variance
# # #         self.measurement_variance = measurement_variance
# # #         self.estimate = 0.0
# # #         self.estimate_error = 1.0
    
# # #     def update(self, measurement):
# # #         # Prediction
# # #         prediction = self.estimate
# # #         prediction_error = self.estimate_error + self.process_variance
        
# # #         # Update
# # #         kalman_gain = prediction_error / (prediction_error + self.measurement_variance)
# # #         self.estimate = prediction + kalman_gain * (measurement - prediction)
# # #         self.estimate_error = (1 - kalman_gain) * prediction_error
        
# # #         return self.estimate

# # # class SmoothTracker:
# # #     def __init__(self, window_size=5):
# # #         self.x_filter = KalmanFilter()
# # #         self.y_filter = KalmanFilter()
# # #         self.z_filter = KalmanFilter()
# # #         self.history = deque(maxlen=window_size)
    
# # #     def update(self, x, y, z):
# # #         smoothed_x = self.x_filter.update(x)
# # #         smoothed_y = self.y_filter.update(y)
# # #         smoothed_z = self.z_filter.update(z)
        
# # #         self.history.append((smoothed_x, smoothed_y, smoothed_z))
        
# # #         return smoothed_x, smoothed_y, smoothed_z
    
# # #     def get_velocity(self):
# # #         if len(self.history) < 2:
# # #             return 0, 0, 0
        
# # #         prev = self.history[-2]
# # #         curr = self.history[-1]
        
# # #         return (curr[0] - prev[0], curr[1] - prev[1], curr[2] - prev[2])

# # # # ============================================================================
# # # # FACE DETECTION (Haar Cascade - More Compatible)
# # # # ============================================================================

# # # class FaceDetector:
# # #     def __init__(self):
# # #         # Using OpenCV's built-in Haar Cascade (no external model needed)
# # #         self.face_cascade = cv2.CascadeClassifier(
# # #             cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
# # #         )
# # #         self.eye_cascade = cv2.CascadeClassifier(
# # #             cv2.data.haarcascades + 'haarcascade_eye.xml'
# # #         )
# # #         self.last_face = None
# # #         self.frame_count = 0
    
# # #     def detect(self, frame):
# # #         """Detect face and return bounding box and landmarks"""
# # #         self.frame_count += 1
        
# # #         # Convert to grayscale for detection
# # #         gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
# # #         # Detect faces
# # #         faces = self.face_cascade.detectMultiScale(
# # #             gray, 
# # #             scaleFactor=1.1, 
# # #             minNeighbors=5, 
# # #             minSize=(100, 100)
# # #         )
        
# # #         if len(faces) == 0:
# # #             return self.last_face
        
# # #         # Get largest face (closest to camera)
# # #         face = max(faces, key=lambda f: f[2] * f[3])
# # #         x, y, w, h = face
        
# # #         # Detect eyes within face region
# # #         face_roi = gray[y:y+h, x:x+w]
# # #         eyes = self.eye_cascade.detectMultiScale(face_roi, scaleFactor=1.1, minNeighbors=10)
        
# # #         # Calculate face center and eye positions
# # #         face_center_x = x + w // 2
# # #         face_center_y = y + h // 2
        
# # #         eye_positions = []
# # #         if len(eyes) >= 2:
# # #             # Sort eyes by x position (left to right)
# # #             eyes = sorted(eyes, key=lambda e: e[0])
# # #             for ex, ey, ew, eh in eyes[:2]:
# # #                 eye_x = x + ex + ew // 2
# # #                 eye_y = y + ey + eh // 2
# # #                 eye_positions.append((eye_x, eye_y))
        
# # #         result = {
# # #             'bbox': (x, y, w, h),
# # #             'center': (face_center_x, face_center_y),
# # #             'eyes': eye_positions,
# # #             'face_width': w
# # #         }
        
# # #         self.last_face = result
# # #         return result

# # # # ============================================================================
# # # # HEAD POSE ESTIMATOR
# # # # ============================================================================

# # # class HeadPoseEstimator:
# # #     def __init__(self, config):
# # #         self.config = config
# # #         self.tracker = SmoothTracker(window_size=config.SMOOTHING_WINDOW)
    
# # #     def estimate_distance(self, face_width_pixels):
# # #         """Calculate distance from camera using face width"""
# # #         if face_width_pixels == 0:
# # #             return 60.0  # Default distance in cm
        
# # #         distance = (self.config.KNOWN_FACE_WIDTH * self.config.FOCAL_LENGTH) / face_width_pixels
# # #         return max(30, min(distance, 150))  # Clamp between 30-150 cm
    
# # #     def estimate_position(self, face_data, frame_shape):
# # #         """Estimate 3D position of head"""
# # #         if not face_data:
# # #             return None
        
# # #         frame_h, frame_w = frame_shape[:2]
# # #         center_x, center_y = face_data['center']
# # #         face_width = face_data['face_width']
        
# # #         # Calculate Z (distance)
# # #         z = self.estimate_distance(face_width)
        
# # #         # Calculate X (horizontal position)
# # #         # Normalize to screen coordinates (-1 to 1)
# # #         x_norm = (center_x - frame_w / 2) / (frame_w / 2)
# # #         x = x_norm * 30  # Scale to cm
        
# # #         # Calculate Y (vertical position)
# # #         y_norm = (center_y - frame_h / 2) / (frame_h / 2)
# # #         y = -y_norm * 20  # Scale to cm (inverted)
        
# # #         # Apply smoothing
# # #         x_smooth, y_smooth, z_smooth = self.tracker.update(x, y, z)
        
# # #         return {
# # #             'x': x_smooth,
# # #             'y': y_smooth,
# # #             'z': z_smooth,
# # #             'raw': (x, y, z)
# # #         }

# # # # ============================================================================
# # # # 3D PARALLAX ENGINE
# # # # ============================================================================

# # # class ParallaxEngine:
# # #     def __init__(self, config):
# # #         self.config = config
# # #         self.layers = []
# # #         self.initialize_layers()
    
# # #     def initialize_layers(self):
# # #         """Create depth layers for parallax effect"""
# # #         for i in range(self.config.DEPTH_LAYERS):
# # #             depth_ratio = i / (self.config.DEPTH_LAYERS - 1)
# # #             depth = depth_ratio * self.config.MAX_DEPTH
            
# # #             layer = {
# # #                 'depth': depth,
# # #                 'offset': (0, 0),
# # #                 'scale': 1.0 + (depth_ratio * 0.1)
# # #             }
# # #             self.layers.append(layer)
    
# # #     def calculate_parallax(self, head_position):
# # #         """Calculate parallax offset for each layer based on head position"""
# # #         if not head_position:
# # #             return [(0, 0) for _ in self.layers]
        
# # #         x, y, z = head_position['x'], head_position['y'], head_position['z']
        
# # #         offsets = []
# # #         for layer in self.layers:
# # #             # Calculate perspective offset based on head position and layer depth
# # #             depth_factor = layer['depth'] / self.config.MAX_DEPTH
            
# # #             # More depth = more movement
# # #             offset_x = -x * depth_factor * self.config.PARALLAX_STRENGTH * 10
# # #             offset_y = -y * depth_factor * self.config.PARALLAX_STRENGTH * 10
            
# # #             # Scale based on distance from camera
# # #             distance_scale = 60.0 / z  # Normalize to 60cm
# # #             offset_x *= distance_scale
# # #             offset_y *= distance_scale
            
# # #             offsets.append((int(offset_x), int(offset_y)))
        
# # #         return offsets

# # # # ============================================================================
# # # # 3D CONTENT RENDERER
# # # # ============================================================================

# # # class ContentRenderer:
# # #     def __init__(self, config):
# # #         self.config = config
# # #         self.content_layers = []
# # #         self.create_demo_content()
    
# # #     def create_demo_content(self):
# # #         """Create demo 3D content with multiple layers"""
# # #         w, h = self.config.SCREEN_WIDTH, self.config.SCREEN_HEIGHT
        
# # #         # Background layer (farthest)
# # #         bg = np.zeros((h, w, 3), dtype=np.uint8)
# # #         cv2.rectangle(bg, (0, 0), (w, h), (20, 20, 40), -1)
        
# # #         # Draw grid
# # #         for i in range(0, w, 100):
# # #             cv2.line(bg, (i, 0), (i, h), (40, 40, 60), 1)
# # #         for i in range(0, h, 100):
# # #             cv2.line(bg, (0, i), (w, i), (40, 40, 60), 1)
        
# # #         self.content_layers.append(bg)
        
# # #         # Middle layers
# # #         for layer_idx in range(1, self.config.DEPTH_LAYERS - 1):
# # #             layer = np.zeros((h, w, 4), dtype=np.uint8)  # RGBA
            
# # #             # Draw circles at different positions
# # #             num_circles = 5
# # #             for i in range(num_circles):
# # #                 x = int(w * (i + 1) / (num_circles + 1))
# # #                 y = int(h / 2)
# # #                 radius = 50 + layer_idx * 20
                
# # #                 # Color based on depth
# # #                 hue = int(180 * layer_idx / self.config.DEPTH_LAYERS)
# # #                 color_bgr = cv2.cvtColor(
# # #                     np.uint8([[[hue, 255, 200]]]), 
# # #                     cv2.COLOR_HSV2BGR
# # #                 )[0][0]
# # #                 color = tuple(map(int, color_bgr)) + (200,)
                
# # #                 cv2.circle(layer, (x, y), radius, color, -1)
            
# # #             self.content_layers.append(layer)
        
# # #         # Foreground layer (closest)
# # #         fg = np.zeros((h, w, 4), dtype=np.uint8)
        
# # #         # Draw floating text
# # #         font = cv2.FONT_HERSHEY_BOLD
# # #         text = "3D PARALLAX EFFECT"
# # #         text_size = cv2.getTextSize(text, font, 2, 3)[0]
# # #         text_x = (w - text_size[0]) // 2
# # #         text_y = h // 4
        
# # #         cv2.putText(fg, text, (text_x, text_y), font, 2, (0, 255, 255, 255), 3)
        
# # #         self.content_layers.append(fg)
    
# # #     def render(self, offsets):
# # #         """Render all layers with parallax offsets"""
# # #         w, h = self.config.SCREEN_WIDTH, self.config.SCREEN_HEIGHT
# # #         output = np.zeros((h, w, 3), dtype=np.uint8)
        
# # #         for idx, (layer, offset) in enumerate(zip(self.content_layers, offsets)):
# # #             offset_x, offset_y = offset
            
# # #             # Create transformation matrix
# # #             M = np.float32([[1, 0, offset_x], [0, 1, offset_y]])
            
# # #             # Apply offset
# # #             if layer.shape[2] == 3:  # BGR
# # #                 shifted = cv2.warpAffine(layer, M, (w, h), borderMode=cv2.BORDER_WRAP)
# # #                 output = cv2.addWeighted(output, 1.0, shifted, 1.0, 0)
# # #             else:  # RGBA
# # #                 shifted = cv2.warpAffine(layer, M, (w, h), borderMode=cv2.BORDER_CONSTANT)
                
# # #                 # Alpha blending
# # #                 alpha = shifted[:, :, 3] / 255.0
# # #                 for c in range(3):
# # #                     output[:, :, c] = (1 - alpha) * output[:, :, c] + alpha * shifted[:, :, c]
        
# # #         return output

# # # # ============================================================================
# # # # MAIN APPLICATION
# # # # ============================================================================

# # # class AI3DScreen:
# # #     def __init__(self):
# # #         self.config = CONFIG
# # #         self.running = False
        
# # #         # Initialize components
# # #         self.face_detector = FaceDetector()
# # #         self.pose_estimator = HeadPoseEstimator(self.config)
# # #         self.parallax_engine = ParallaxEngine(self.config)
# # #         self.renderer = ContentRenderer(self.config)
        
# # #         # Camera
# # #         self.camera = None
        
# # #         # State
# # #         self.current_head_position = None
# # #         self.fps = 0
# # #         self.frame_time = 0
        
# # #     def initialize_camera(self):
# # #         """Initialize camera with optimal settings"""
# # #         self.camera = cv2.VideoCapture(self.config.CAMERA_ID)
# # #         self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.CAMERA_WIDTH)
# # #         self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.CAMERA_HEIGHT)
# # #         self.camera.set(cv2.CAP_PROP_FPS, self.config.CAMERA_FPS)
# # #         self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
# # #         # Verify camera opened
# # #         if not self.camera.isOpened():
# # #             raise RuntimeError("Failed to open camera")
        
# # #         print(f"Camera initialized: {int(self.camera.get(3))}x{int(self.camera.get(4))} @ {int(self.camera.get(5))}fps")
    
# # #     def process_frame(self, frame):
# # #         """Process camera frame and detect face"""
# # #         # Detect face (with frame skipping for performance)
# # #         face_data = self.face_detector.detect(frame)
        
# # #         # Estimate head position
# # #         head_position = self.pose_estimator.estimate_position(face_data, frame.shape)
        
# # #         return face_data, head_position
    
# # #     def render_3d_scene(self, head_position):
# # #         """Render 3D scene with parallax effect"""
# # #         # Calculate parallax offsets
# # #         offsets = self.parallax_engine.calculate_parallax(head_position)
        
# # #         # Render content
# # #         output = self.renderer.render(offsets)
        
# # #         return output
    
# # #     def draw_debug_info(self, frame, face_data, head_position):
# # #         """Draw debug information on frame"""
# # #         if face_data:
# # #             # Draw face bounding box
# # #             x, y, w, h = face_data['bbox']
# # #             cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
# # #             # Draw face center
# # #             cx, cy = face_data['center']
# # #             cv2.circle(frame, (cx, cy), 5, (0, 255, 255), -1)
            
# # #             # Draw eyes
# # #             for eye_x, eye_y in face_data['eyes']:
# # #                 cv2.circle(frame, (eye_x, eye_y), 3, (255, 0, 255), -1)
        
# # #         if head_position:
# # #             # Display position info
# # #             info_text = [
# # #                 f"X: {head_position['x']:.1f}cm",
# # #                 f"Y: {head_position['y']:.1f}cm",
# # #                 f"Z: {head_position['z']:.1f}cm",
# # #                 f"FPS: {self.fps:.1f}"
# # #             ]
            
# # #             for i, text in enumerate(info_text):
# # #                 cv2.putText(frame, text, (10, 30 + i*30), 
# # #                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
# # #         return frame
    
# # #     def run(self):
# # #         """Main application loop"""
# # #         self.running = True
# # #         self.initialize_camera()
        
# # #         print("\n" + "="*60)
# # #         print("AI-Powered 3D Screen System - RUNNING")
# # #         print("="*60)
# # #         print("\nControls:")
# # #         print("  Q - Quit")
# # #         print("  D - Toggle debug view")
# # #         print("  +/- - Adjust parallax strength")
# # #         print("\nMove your head to see the 3D effect!")
# # #         print("="*60 + "\n")
        
# # #         show_debug = True
# # #         frame_times = deque(maxlen=30)
        
# # #         try:
# # #             while self.running:
# # #                 start_time = time.time()
                
# # #                 # Capture frame
# # #                 ret, frame = self.camera.read()
# # #                 if not ret:
# # #                     print("Failed to capture frame")
# # #                     break
                
# # #                 # Flip frame for mirror effect
# # #                 frame = cv2.flip(frame, 1)
                
# # #                 # Process frame
# # #                 face_data, head_position = self.process_frame(frame)
# # #                 self.current_head_position = head_position
                
# # #                 # Render 3D scene
# # #                 scene = self.render_3d_scene(head_position)
                
# # #                 # Draw debug info on camera feed
# # #                 if show_debug:
# # #                     debug_frame = self.draw_debug_info(frame.copy(), face_data, head_position)
# # #                     # Resize debug view to fit in corner
# # #                     debug_small = cv2.resize(debug_frame, (320, 240))
# # #                     scene[0:240, 0:320] = debug_small
                
# # #                 # Display
# # #                 cv2.imshow('3D Screen Output', scene)
                
# # #                 # Calculate FPS
# # #                 frame_time = time.time() - start_time
# # #                 frame_times.append(frame_time)
# # #                 self.fps = 1.0 / (sum(frame_times) / len(frame_times))
                
# # #                 # Handle keyboard input
# # #                 key = cv2.waitKey(1) & 0xFF
# # #                 if key == ord('q'):
# # #                     break
# # #                 elif key == ord('d'):
# # #                     show_debug = not show_debug
# # #                 elif key == ord('+') or key == ord('='):
# # #                     self.config.PARALLAX_STRENGTH = min(1.0, self.config.PARALLAX_STRENGTH + 0.05)
# # #                     print(f"Parallax strength: {self.config.PARALLAX_STRENGTH:.2f}")
# # #                 elif key == ord('-'):
# # #                     self.config.PARALLAX_STRENGTH = max(0.0, self.config.PARALLAX_STRENGTH - 0.05)
# # #                     print(f"Parallax strength: {self.config.PARALLAX_STRENGTH:.2f}")
                
# # #                 # Frame rate limiting
# # #                 target_frame_time = 1.0 / self.config.MAX_FPS
# # #                 sleep_time = target_frame_time - frame_time
# # #                 if sleep_time > 0:
# # #                     time.sleep(sleep_time)
        
# # #         except KeyboardInterrupt:
# # #             print("\nShutting down...")
        
# # #         finally:
# # #             self.cleanup()
    
# # #     def cleanup(self):
# # #         """Clean up resources"""
# # #         self.running = False
# # #         if self.camera:
# # #             self.camera.release()
# # #         cv2.destroyAllWindows()
# # #         print("Cleanup complete")

# # # # ============================================================================
# # # # ENTRY POINT
# # # # ============================================================================

# # # if __name__ == "__main__":
# # #     try:
# # #         app = AI3DScreen()
# # #         app.run()
# # #     except Exception as e:
# # #         print(f"Error: {e}")
# # #         import traceback
# # #         traceback.print_exc()