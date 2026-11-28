"""
Dashboard — PyQt5 main window with a rotatable 3-D skeleton viewport
and live sensor-status panel for the realtime motion prediction system.
"""

import math
import os
import queue
import time
import numpy as np
import pandas as pd

from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *

from system.prediction_engine import IMU_COLS, POSE_COLS


# ====================================================================== #
#  Skeleton topology — defines bone connections between the 17 keypoints
# ====================================================================== #
SKELETON_CONNECTIONS = [
    # Shoulder line
    (1, 2),
    # Left arm
    (1, 3),
    (3, 5),
    # Right arm
    (2, 4),
    (4, 6),
    # Torso
    (1, 7),
    (2, 8),
    (7, 8),
    # Left leg
    (7, 9),
    (9, 11),
    (11, 13),
    (13, 15),
    # Right leg
    (8, 10),
    (10, 12),
    (12, 14),
    (14, 16),
]

JOINT_LABELS = [
    "Head", "L Shoulder", "R Shoulder",
    "L Elbow", "R Elbow", "L Wrist", "R Wrist",
    "L Hip", "R Hip", "L Knee", "R Knee",
    "L Ankle", "R Ankle", "L Heel", "R Heel",
    "L Foot", "R Foot",
]


# ====================================================================== #
#  Calibration countdown dialog 
# ====================================================================== #
class CalibrationDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Calibration Countdown")
        self.setFixedSize(400, 500)
        self.countdown = 5
        self.setStyleSheet("""
            QDialog { background-color: #1e1e1e; }
            QLabel { color: #ffffff; font-family: 'Segoe UI', Inter, sans-serif; }
        """)
        
        layout = QVBoxLayout(self)
        
        instruction = QLabel("Please place all 5 IMU sensors on \n a flat surface in the same orientation. \n (Align all sensors in the same direction.)")
        instruction.setAlignment(Qt.AlignCenter)
        instruction.setStyleSheet("font-size: 18px; font-weight: bold; color: #bb86fc;")
        layout.addWidget(instruction)

        self.img_label = QLabel()
        self.img_label.setAlignment(Qt.AlignCenter)

        image_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "img",
            "Sensor_position.png"
        )
        
        pixmap = QPixmap(image_path)

        # Scale while keeping aspect ratio
        if not pixmap.isNull():
            pixmap = pixmap.scaled(
                250, 300,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self.img_label.setPixmap(pixmap)
        else:
            self.img_label.setText("Image not found!")

        layout.addWidget(self.img_label)
        
        self.timer_label = QLabel(f"Calibrating in {self.countdown}...")
        self.timer_label.setAlignment(Qt.AlignCenter)
        self.timer_label.setStyleSheet("font-size: 36px; color: #cf6679; font-weight: bold;")
        layout.addWidget(self.timer_label)
        
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_timer)
        self.timer.start(1000)        

    def update_timer(self):
        self.countdown -= 1
        if self.countdown > 0:
            self.timer_label.setText(f"Calibrating in {self.countdown}...")
        else:
            self.timer.stop()
            self.accept()


# ====================================================================== #
#  Fast PyQt5 3-D skeleton canvas (replaces slow Matplotlib Axes3D)
# ====================================================================== #
class Skeleton3DCanvas(QWidget):
    """
    Hardware-friendly QPainter 3-D viewport that renders the 17-joint skeleton
    in under ~1 ms per frame so 20 Hz live predictions display without lag.

    Upright Coordinate Mapping:
      plot_x = coords[:, 0]  (Lateral: Left/Right, MediaPipe X)
      plot_y = coords[:, 2]  (Depth: Front/Back, MediaPipe Z)
      plot_z = coords[:, 1]  (Height: Up/Down, MediaPipe -Y from cv_module)
    """

    def __init__(self, parent=None, width=9, height=7, dpi=100):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(420, 360)

        self._default_elev = 15.0
        self._default_azim = -70.0
        self._elev = self._default_elev
        self._azim = self._default_azim
        self._zoom = 1.0
        self._last_mouse_pos = None

        # Fixed isotropic metric viewport (1.8 m span on all 3 axes: X, Y, Z)
        self._span = 0.9
        self._z_min = -1.05
        self._z_max = 0.75
        self._center = np.array([0.0, 0.0, (self._z_min + self._z_max) * 0.5], dtype=np.float64)

        self._coords = None

        # Pre-computed static wireframe box corners
        s = self._span
        z0, z1 = self._z_min, self._z_max
        self._box_verts = np.array([
            [-s, -s, z0], [ s, -s, z0], [ s,  s, z0], [-s,  s, z0],
            [-s, -s, z1], [ s, -s, z1], [ s,  s, z1], [-s,  s, z1],
        ], dtype=np.float64)
        self._box_edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        # Floor grid lines on z = z_min
        grid_lines = []
        for v in np.linspace(-s, s, 5)[1:-1]:
            grid_lines.append((np.array([-s, v, z0]), np.array([s, v, z0])))
            grid_lines.append((np.array([v, -s, z0]), np.array([v, s, z0])))
        self._floor_grid = grid_lines

    def set_view(self, elev, azim):
        """Set camera perspective without resetting skeleton state."""
        self._elev = max(-89.0, min(89.0, float(elev)))
        self._azim = float(azim)
        self.update()

    def reset_view(self):
        self._zoom = 1.0
        self.set_view(self._default_elev, self._default_azim)

    def update_skeleton(self, coords):
        """Update skeleton joint and bone positions with new (17, 3) coordinates."""
        if coords is None or len(coords) != 17:
            return
        arr = np.asarray(coords, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            return
        self._coords = arr.copy()
        self.update()

    # ------------------------------------------------------------------ #
    #  Mouse orbit & zoom
    # ------------------------------------------------------------------ #
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._last_mouse_pos = event.pos()
            event.accept()

    def mouseMoveEvent(self, event):
        if self._last_mouse_pos is not None and (event.buttons() & Qt.LeftButton):
            delta = event.pos() - self._last_mouse_pos
            self._last_mouse_pos = event.pos()
            self._azim -= delta.x() * 0.5
            self._elev = max(-89.0, min(89.0, self._elev + delta.y() * 0.5))
            self.update()
            event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._last_mouse_pos = None
            event.accept()

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120.0
        if steps:
            self._zoom = max(0.5, min(3.0, self._zoom * (1.1 ** steps)))
            self.update()
        event.accept()

    # ------------------------------------------------------------------ #
    #  3-D -> 2-D projection & rendering
    # ------------------------------------------------------------------ #
    def _camera_basis(self):
        elev_r = math.radians(self._elev)
        azim_r = math.radians(self._azim)
        ce, se = math.cos(elev_r), math.sin(elev_r)
        ca, sa = math.cos(azim_r), math.sin(azim_r)
        cam_dir = np.array([ce * ca, ce * sa, se], dtype=np.float64)
        right = np.array([-sa, ca, 0.0], dtype=np.float64)
        up = np.cross(cam_dir, right)
        return right, up, cam_dir

    def _project(self, pts, right, up, cam_dir, cx, cy, scale):
        rel = pts - self._center
        sx = rel @ right
        sy = rel @ up
        depth = rel @ cam_dir
        focal = 6.0
        persp = focal / np.maximum(focal - depth, 0.5)
        px = cx + sx * persp * scale
        py = cy - sy * persp * scale
        return px, py, depth

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()

        # Outer dark frame + inner 3-D plot background
        painter.fillRect(0, 0, w, h, QColor('#121212'))
        margin = 14
        painter.fillRect(margin, margin, max(1, w - 2 * margin), max(1, h - 2 * margin), QColor('#1e1e1e'))

        cx, cy = w * 0.5, h * 0.5
        scale = min(w, h) * 0.36 * self._zoom
        right, up, cam_dir = self._camera_basis()

        # Draw bounding wireframe cube & floor grid
        bx, by, _ = self._project(self._box_verts, right, up, cam_dir, cx, cy, scale)
        painter.setPen(QPen(QColor('#333333'), 1.0))
        for a, b in self._box_edges:
            painter.drawLine(QPointF(bx[a], by[a]), QPointF(bx[b], by[b]))

        painter.setPen(QPen(QColor('#282828'), 1.0))
        for p0, p1 in self._floor_grid:
            gx, gy, _ = self._project(np.vstack([p0, p1]), right, up, cam_dir, cx, cy, scale)
            painter.drawLine(QPointF(gx[0], gy[0]), QPointF(gx[1], gy[1]))

        # Subtle axis labels along bottom/side cube edges
        painter.setPen(QColor('#777777'))
        painter.setFont(QFont('Segoe UI', 8))
        label_pts = np.array([
            [0.0, -self._span, self._z_min],
            [self._span, 0.0, self._z_min],
            [-self._span, -self._span, (self._z_min + self._z_max) * 0.5],
        ], dtype=np.float64)
        lx, ly, _ = self._project(label_pts, right, up, cam_dir, cx, cy, scale)
        for idx, text in enumerate(("X (Lateral, m)", "Depth (m)", "Height (m)")):
            painter.drawText(QPointF(lx[idx] - 28, ly[idx] + 14), text)

        if self._coords is None:
            painter.setPen(QColor('#777777'))
            painter.setFont(QFont('Segoe UI', 14))
            painter.drawText(self.rect(), Qt.AlignCenter, "Waiting for data...")
            return

        # Transform MediaPipe world coords to upright 3-D plot space
        pts3d = np.column_stack([
            self._coords[:, 0],
            self._coords[:, 2],
            self._coords[:, 1],
        ]).astype(np.float64)
        px, py, depth = self._project(pts3d, right, up, cam_dir, cx, cy, scale)

        # Neck segment: Head (0) -> Shoulder midpoint (1, 2)
        sm3d = (pts3d[1] + pts3d[2]) * 0.5
        sm_x, sm_y, sm_d = self._project(sm3d[None, :], right, up, cam_dir, cx, cy, scale)

        # Depth-sort bones and joints back-to-front
        draw_items = []
        for a, b in SKELETON_CONNECTIONS:
            d = 0.5 * (depth[a] + depth[b])
            draw_items.append((d, 'line', a, b, '#03dac6', 2.6))
        draw_items.append((0.5 * (depth[0] + float(sm_d[0])), 'neck', 0, None, '#448aff', 3.0))
        for j in range(1, 17):
            draw_items.append((depth[j], 'joint', j, None, '#03dac6', 5.0))
        draw_items.append((depth[0], 'joint', 0, None, '#448aff', 7.5))

        draw_items.sort(key=lambda item: item[0])
        for _, kind, a, b, color_hex, size in draw_items:
            color = QColor(color_hex)
            if kind == 'line':
                painter.setPen(QPen(color, size, Qt.SolidLine, Qt.RoundCap))
                painter.drawLine(QPointF(px[a], py[a]), QPointF(px[b], py[b]))
            elif kind == 'neck':
                painter.setPen(QPen(color, size, Qt.SolidLine, Qt.RoundCap))
                painter.drawLine(QPointF(px[0], py[0]), QPointF(float(sm_x[0]), float(sm_y[0])))
            else:
                painter.setPen(Qt.NoPen)
                painter.setBrush(QBrush(color))
                painter.drawEllipse(QPointF(px[a], py[a]), size, size)


# ====================================================================== #
#  Main Dashboard window
# ====================================================================== #
class Dashboard(QMainWindow):
    """
    PyQt5 main window for the realtime motion prediction system.
    """

    def __init__(self, ble_cmd_queue, sync_queue, pose_queue,
                 ble_status_queue, sync_engine, prediction_engine,
                 target_devices):
        super().__init__()
        self.ble_cmd_queue = ble_cmd_queue
        self.sync_queue = sync_queue
        self.pose_queue = pose_queue
        self.ble_status_queue = ble_status_queue
        self.sync_engine = sync_engine
        self.prediction_engine = prediction_engine
        self.target_devices = target_devices
        self.device_status = {dev: "disconnected" for dev in target_devices}
        self._last_sample_token = {dev: None for dev in target_devices}
        self._data_styled = {dev: False for dev in target_devices}
        self._last_pred_fps = None

        self._init_ui()

        # Polling timer — 50 Hz so 20 Hz predictions render without UI lag
        self._timer = QTimer()
        self._timer.timeout.connect(self._poll)
        self._timer.start(20)

        self._sync_frames = 0
        self._last_fps_time = QDateTime.currentMSecsSinceEpoch()

    def closeEvent(self, event):
        self._timer.stop()
        super().closeEvent(event)

    # ------------------------------------------------------------------ #
    #  UI construction
    # ------------------------------------------------------------------ #
    def _init_ui(self):
        self.setWindowTitle("AI MoCap — Realtime Motion Prediction")
        self.setGeometry(80, 40, 1650, 950)

        # ---- Global dark theme ---- #
        self.setStyleSheet("""
            QMainWindow { background-color: #121212; }
            QWidget     { color: #e0e0e0; font-family: 'Segoe UI', Inter, sans-serif; }
            QGroupBox {
                border: 1px solid #333333; 
                border-radius: 8px;
                margin-top: 15px; 
                padding-top: 15px;
                padding-left: 10px;
                padding-right: 10px;
                font-size: 20px; 
                font-weight: bold;
                background-color: #1e1e1e;
            }
            QGroupBox::title {
                subcontrol-origin: margin; subcontrol-position: top left;
                padding: 0 10px; color: #bb86fc; left: 10px;
            }
            QPushButton {
                background-color: #333333; color: #ffffff; border: none;
                border-radius: 6px; padding: 10px 15px;
                font-weight: bold; font-size: 14px;
            }
            QPushButton:hover  { background-color: #444444; }
            QPushButton:pressed { background-color: #555555; }
        """)

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)

        # ============ Left panel (3-D viewport + controls) ============ #
        left_panel = QVBoxLayout()
        left_panel.setSpacing(10)

        # 3-D canvas
        self.canvas = Skeleton3DCanvas(self, width=9, height=7, dpi=100)

        # Camera view quick presets bar
        cam_bar = QHBoxLayout()
        cam_bar.setSpacing(8)

        lbl_cam = QLabel("Camera View:")
        lbl_cam.setStyleSheet("color: #bb86fc; font-weight: bold; font-size: 13px;")
        cam_bar.addWidget(lbl_cam)

        btn_persp = QPushButton("Perspective")
        btn_persp.setFixedHeight(35)
        btn_persp.clicked.connect(lambda: self.canvas.set_view(15, -70))
        cam_bar.addWidget(btn_persp)

        btn_front = QPushButton("Front")
        btn_front.setFixedHeight(35)
        btn_front.clicked.connect(lambda: self.canvas.set_view(0, -90))
        cam_bar.addWidget(btn_front)

        btn_side = QPushButton("Side")
        btn_side.setFixedHeight(35)
        btn_side.clicked.connect(lambda: self.canvas.set_view(0, 0))
        cam_bar.addWidget(btn_side)

        btn_top = QPushButton("Top")
        btn_top.setFixedHeight(35)
        btn_top.clicked.connect(lambda: self.canvas.set_view(89, -90))
        cam_bar.addWidget(btn_top)

        btn_reset = QPushButton("Reset Camera")
        btn_reset.setFixedHeight(35)
        btn_reset.setStyleSheet("QPushButton { background-color: #2c3e50; }")
        btn_reset.clicked.connect(self.canvas.reset_view)
        cam_bar.addWidget(btn_reset)

        cam_bar.addStretch()

        self.blender_checkbox = QCheckBox("Send Data to Blender")
        self.blender_checkbox.setStyleSheet("""
            QCheckBox {
                color: #e0e0e0; font-weight: bold; font-size: 13px; spacing: 6px;
            }
            QCheckBox::indicator {
                width: 18px; height: 18px; border-radius: 4px;
                border: 1px solid #bb86fc; background-color: #2c2c2c;
            }
            QCheckBox::indicator:checked {
                background-color: #03dac6; border-color: #03dac6;
            }
        """)
        self.blender_checkbox.setChecked(self.prediction_engine.is_blender_streaming())
        self.blender_checkbox.toggled.connect(self._toggle_blender_streaming)
        cam_bar.addWidget(self.blender_checkbox)

        left_panel.addLayout(cam_bar)
        left_panel.addWidget(self.canvas, stretch=1)

        # Controls bar
        controls_row = QHBoxLayout()
        controls_row.setSpacing(15)

        ctrl_group = QGroupBox("System Controls")
        ctrl_layout = QHBoxLayout()
        ctrl_layout.setContentsMargins(15, 15, 15, 15)
        ctrl_layout.setSpacing(10)

        self.calib_btn = QPushButton("Calibrate All Sensors")
        self.calib_btn.setMinimumHeight(55)
        self.calib_btn.setStyleSheet("""
            QPushButton       { background-color: #1f618d; font-size: 15px; }
            QPushButton:hover { background-color: #2980b9; }
        """)
        self.calib_btn.clicked.connect(self._start_calibration)
        ctrl_layout.addWidget(self.calib_btn)

        self.prediction_btn = QPushButton("Start Prediction")
        self.prediction_btn.setMinimumHeight(55)
        self.prediction_btn.setStyleSheet("""
            QPushButton       { background-color: #2e7d32; font-size: 15px; }
            QPushButton:hover { background-color: #388e3c; }
        """)
        self.prediction_btn.clicked.connect(self._toggle_prediction)
        ctrl_layout.addWidget(self.prediction_btn)

        ctrl_group.setLayout(ctrl_layout)
        controls_row.addWidget(ctrl_group, stretch=4)

        ctrl_group_text = QGroupBox("System Information")
        ctrl_layout_text = QHBoxLayout()
        ctrl_layout_text.setContentsMargins(15, 15, 15, 15)        
        ctrl_layout_text.setSpacing(50)
        
        self.pred_fps_label = QLabel("Prediction FPS: --")
        self.pred_fps_label.setStyleSheet(
            "font-size: 18px; font-weight: bold; color: #b3b3b3; border: 1px solid #333333; border-radius: 6px; padding: 5px;"
        )
        self.pred_fps_label.setAlignment(Qt.AlignHCenter | Qt.AlignVCenter)
        self.pred_fps_label.setFixedWidth(180)
        ctrl_layout_text.addWidget(self.pred_fps_label)

        self.active_nodes_label = QLabel("Active Nodes: 0/5")
        self.active_nodes_label.setStyleSheet(
            "font-size: 18px; font-weight: bold; color: #b3b3b3; border: 1px solid #333333; border-radius: 6px; padding: 5px;"
        )
        self.active_nodes_label.setAlignment(Qt.AlignHCenter | Qt.AlignVCenter)
        self.active_nodes_label.setFixedWidth(180)
        ctrl_layout_text.addWidget(self.active_nodes_label)

        self.sync_fps_label = QLabel("Sync FPS: 0")
        self.sync_fps_label.setStyleSheet(
            "font-size: 18px; font-weight: bold; color: #b3b3b3; border: 1px solid #333333; border-radius: 6px; padding: 5px;"
        )
        self.sync_fps_label.setAlignment(Qt.AlignHCenter | Qt.AlignVCenter)
        self.sync_fps_label.setFixedWidth(140)
        ctrl_layout_text.addWidget(self.sync_fps_label)

        ctrl_group_text.setLayout(ctrl_layout_text)
        controls_row.addWidget(ctrl_group_text, stretch=4)

        left_panel.addLayout(controls_row)

        main_layout.addLayout(left_panel, 7)

        # ============ Right panel (sensor cards) ============ #
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setStyleSheet(
            "QScrollArea { border: none; background-color: transparent; }"
            "QScrollBar:vertical { background: #121212; width: 12px; }"
            "QScrollBar::handle:vertical { background: #333333; border-radius: 6px; }"
        )

        right_widget = QWidget()
        right_widget.setStyleSheet("background-color: transparent;")
        right_scroll.setWidget(right_widget)

        right_panel = QVBoxLayout(right_widget)
        right_panel.setSpacing(10)
        right_panel.setContentsMargins(0, 0, 10, 0)
        self.status_labels = {}

        for dev in self.target_devices:
            group = QGroupBox(dev)
            glayout = QVBoxLayout()
            glayout.setContentsMargins(15, 15, 15, 10)
            glayout.setSpacing(8)

            lbl_status = QLabel("Status: SCANNING")
            lbl_status.setStyleSheet(
                "color: #ffa000; font-size: 14px; font-weight: bold; "
                "letter-spacing: 1px;"
            )

            lbl_data = QLabel("Data: Waiting for stream...")
            lbl_data.setMinimumHeight(40)
            lbl_data.setStyleSheet(
                "font-size: 13px; font-family: 'Consolas', monospace; "
                "color: #a0a0a0;"
            )

            btn_calib = QPushButton("Calibrate Node")
            btn_calib.setMinimumHeight(35)
            btn_calib.setStyleSheet("""
                QPushButton       { background-color: #2c3e50; font-size: 13px; padding: 5px; }
                QPushButton:hover { background-color: #34495e; }
            """)
            btn_calib.clicked.connect(
                lambda checked, d=dev: self._calibrate_single(d)
            )

            glayout.addWidget(lbl_status)
            glayout.addWidget(lbl_data)
            glayout.addWidget(btn_calib)
            group.setLayout(glayout)
            right_panel.addWidget(group)

            self.status_labels[dev] = {
                'status': lbl_status,
                'data': lbl_data,
                'group': group,
            }

        right_panel.addStretch()
        main_layout.addWidget(right_scroll, 3)

    # ------------------------------------------------------------------ #
    #  Calibration
    # ------------------------------------------------------------------ #
    def _start_calibration(self):
        dialog = CalibrationDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            for dev in self.target_devices:
                self.ble_cmd_queue.put({'device': dev, 'action': 'calibrate'})

    def _calibrate_single(self, device):
        self.ble_cmd_queue.put({'device': device, 'action': 'calibrate'})

    def _toggle_blender_streaming(self, enabled):
        self.prediction_engine.set_blender_streaming(enabled)

    def _toggle_prediction(self):
        if self.prediction_engine.is_prediction_enabled():
            self.prediction_engine.stop_prediction()
            self.prediction_btn.setText("Start Prediction")
            self.prediction_btn.setStyleSheet("""
                QPushButton       { background-color: #2e7d32; font-size: 15px; }
                QPushButton:hover { background-color: #388e3c; }
            """)
            return

        if not self.sync_engine.clock_sync_locked:
            sample_counts = self.sync_engine.clock_sync.sample_counts()
            details = ", ".join(
                f"{device}: {count}/{self.sync_engine.clock_sync.minimum_samples}"
                for device, count in sample_counts.items()
            )
            QMessageBox.warning(
                self,
                "Clock Sync Not Ready",
                "Prediction can start after every IMU has enough clock-sync "
                f"samples.\n{details}",
            )
            return

        self.prediction_engine.start_prediction()
        self.prediction_btn.setText("Stop Prediction")
        self.prediction_btn.setStyleSheet("""
            QPushButton       { background-color: #c62828; font-size: 15px; }
            QPushButton:hover { background-color: #e53935; }
        """)

    # ------------------------------------------------------------------ #
    #  Periodic UI update (~30 FPS)
    # ------------------------------------------------------------------ #
    def _poll(self):
        self._update_ble_status()
        self._update_sensor_readouts()
        self._update_skeleton()
        self._update_fps()

    # ---- BLE status badges ---- #
    def _update_ble_status(self):
        while not self.ble_status_queue.empty():
            stat = self.ble_status_queue.get()
            dev, status = stat['device'], stat['status']
            self.device_status[dev] = status

            if dev not in self.status_labels:
                continue
            lbl = self.status_labels[dev]['status']
            grp = self.status_labels[dev]['group']
            lbl.setText(f"Status: {status.upper()}")

            colour_map = {
                'connected':   '#4caf50',
                'calibrated':  '#03dac6',
            }
            err_states = {'error', 'not found', 'disconnected'}
            if status in colour_map:
                c = colour_map[status]
            elif status in err_states:
                c = '#cf6679'
            else:
                c = '#ffa000'

            lbl.setStyleSheet(
                f"color: {c}; font-size: 14px; font-weight: bold; "
                f"letter-spacing: 1px;"
            )
            grp.setStyleSheet(
                f"QGroupBox {{ border: 1px solid {c}; border-radius: 8px; "
                f"margin-top: 15px; padding-top: 15px; "
                f"background-color: #1e1e1e; }}"
                f"QGroupBox::title {{ color: {c}; subcontrol-origin: margin; "
                f"subcontrol-position: top left; padding: 0 10px; left: 10px; }}"
            )

        active = sum(
            1 for s in self.device_status.values()
            if s in ('connected', 'calibrated')
        )
        self.active_nodes_label.setText(f"Active Nodes: {active}/5")

    # ---- Live IMU readouts from sync engine ---- #
    def _update_sensor_readouts(self):
        for dev in self.target_devices:
            sample = self.sync_engine.latest_samples.get(dev)
            if sample is None:
                continue
            token = (sample.get('arrival_sync_time'), sample.get('node_time'))
            if token == self._last_sample_token[dev]:
                continue
            self._last_sample_token[dev] = token
            text = (
                f"A: {sample['ax']:>6.2f}, {sample['ay']:>6.2f}, "
                f"{sample['az']:>6.2f}\n"
                f"G: {sample['gx']:>6.2f}, {sample['gy']:>6.2f}, "
                f"{sample['gz']:>6.2f}"
            )
            lbl = self.status_labels[dev]['data']
            lbl.setText(text)
            if not self._data_styled[dev]:
                lbl.setStyleSheet(
                    "font-size: 13px; font-family: 'Consolas', monospace; "
                    "color: #03dac6;"
                )
                self._data_styled[dev] = True

    # ---- 3-D skeleton ---- #
    def _update_skeleton(self):
        latest = None
        while not self.pose_queue.empty():
            latest = self.pose_queue.get()
            self._sync_frames += 1

        if latest is not None:
            self.canvas.update_skeleton(latest['coords'])

    # ---- FPS counters ---- #
    def _update_fps(self):
        now = QDateTime.currentMSecsSinceEpoch()
        if now - self._last_fps_time >= 1000:
            if hasattr(self.sync_engine, 'sync_fps'):
                self.sync_fps_label.setText(f"Sync FPS: {self.sync_engine.sync_fps}")
            else:
                self.sync_fps_label.setText(f"Sync FPS: {self._sync_frames}")
            self._sync_frames = 0
            self._last_fps_time = now

        # Prediction FPS from the engine
        pred_fps = self.prediction_engine.inference_fps
        if pred_fps != self._last_pred_fps:
            self._last_pred_fps = pred_fps
            self.pred_fps_label.setText(f"Prediction FPS: {pred_fps}")
