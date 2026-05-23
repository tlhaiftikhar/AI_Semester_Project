from __future__ import annotations

import heapq
import math
import threading
import time
from typing import Dict, FrozenSet, List, Optional, Tuple

import pygame
import pygame.gfxdraw

from main_simulation import CityMindSimulation
from shared_city_graph import Position
from citymind_assets import SpriteSheet, location_type_to_sprite_key, preload_defaults


WINDOW_W = 1280
WINDOW_H = 800
GRID_PAD = 16
GRID_AREA_W = 760
GRID_AREA_H = 760
PANEL_X = GRID_AREA_W
PANEL_W = WINDOW_W - GRID_AREA_W


THEME: Dict[str, object] = {
    "bg": (247, 248, 251),
    "panel_bg": (255, 255, 255),
    "panel_border": (220, 222, 230),
    "text_primary": (29, 35, 51),
    "text_muted": (110, 116, 134),
    "accent_primary": (74, 120, 255),
    "accent_primary_hover": (96, 138, 255),
    "accent_primary_active": (54, 100, 230),
    "accent_success": (52, 199, 126),
    "accent_warning": (255, 184, 77),
    "accent_danger": (255, 91, 91),
    "btn_bg": (236, 239, 246),
    "btn_bg_hover": (224, 230, 244),
    "btn_bg_active": (110, 170, 240),
    "btn_border": (200, 207, 222),
    "grid_line": (210, 215, 226),
    "selection": (255, 196, 0),
}


LEGEND_ICON_PX = 14
PANEL_ICON_PX = 14
INSPECTOR_ICON_PX = 26


LOCATION_COLOR: Dict[str, Tuple[int, int, int]] = {
    "Hospital": (255, 95, 95),
    "School": (88, 142, 246),
    "Industrial": (170, 120, 75),
    "Residential": (78, 194, 122),
    "Power Plant": (255, 200, 70),
    "Ambulance Depot": (44, 47, 58),
    "Empty": (233, 238, 245),
}


RISK_COLOR: Dict[str, Tuple[int, int, int]] = {
    "Low": (90, 200, 130),
    "Medium": (255, 196, 80),
    "High": (235, 88, 88),
}


def _draw_rounded_rect(surface: pygame.Surface, color: Tuple[int, int, int], rect: pygame.Rect, radius: int = 8, border: int = 0, border_color: Optional[Tuple[int, int, int]] = None) -> None:
    pygame.draw.rect(surface, color, rect, border_radius=radius)
    if border > 0 and border_color is not None:
        pygame.draw.rect(surface, border_color, rect, width=border, border_radius=radius)


class CityMindUI:
    def __init__(self, rows: int = 20, cols: int = 20, seed: int = 11) -> None:
        pygame.init()
        pygame.display.set_caption("CityMind - Urban Intelligence System")
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        self.font = pygame.font.SysFont("segoeui", 14)
        self.font_small = pygame.font.SysFont("segoeui", 12)
        self.font_bold = pygame.font.SysFont("segoeui", 16, bold=True)
        self.clock = pygame.time.Clock()

        self.sprites = SpriteSheet()
        preload_defaults(self.sprites)

        self.rows = rows
        self.cols = cols
        self.simulation = CityMindSimulation(rows=rows, cols=cols, seed=seed)
        self.simulation_initialized = False
        self.current_step = 0
        self.max_steps = 20
        self.is_playing = False
        self.play_interval_ms = 900
        self.last_play_tick = 0

        self.show_roads = True
        self.show_ambulance_coverage = False
        self.show_risk_heatmap = False

        self.zoom_level = 1.0
        self.zoom_target = 1.0
        self.zoom_animation_speed = 9.0
        self.cell_size = self._compute_cell_size()
        self.grid_origin = (GRID_PAD, GRID_PAD + 24)
        self.pan_offset_x = 0.0
        self.pan_offset_y = 0.0
        self.is_panning = False
        self.pan_start_mouse: Optional[Tuple[int, int]] = None
        self.pan_start_offset: Optional[Tuple[float, float]] = None

        self.hover_cell: Optional[Position] = None
        self.selected_cell: Optional[Position] = None
        self.hovered_button: Optional[str] = None

        self.team_render_pos: Optional[Tuple[float, float]] = None
        self.amb_render_positions: List[Tuple[float, float]] = []
        self.team_speed_cells_per_sec = 4.5
        self.amb_speed_cells_per_sec = 6.5

        self.coverage_pulse_t = 0.0
        self.coverage_pulse_period_sec = 1.4
        self.coverage_ring_count = 2

        self.flood_animations: List[Dict] = []
        self.flood_animation_duration_ms = 1200
        self.previous_blocked_edges: set = set()

        self.overlay_surface = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA).convert_alpha()
        self.text_cache: Dict[Tuple, pygame.Surface] = {}

        self.log_scroll_offset = 0
        self.log_panel_rect: Optional[pygame.Rect] = None
        self.log_inner_rect: Optional[pygame.Rect] = None
        self.event_first_seen: Dict[int, int] = {}
        self.log_fade_duration_ms = 300
        self.log_line_height = 16

        self.button_ripples: List[Dict] = []
        self.ripple_duration_ms = 360
        self.button_pressed_action: Optional[str] = None
        self.hover_cell_started_at: Optional[int] = None
        self.tooltip_delay_ms = 200
        self.tooltip_fade_in_ms = 180

        self.selection_pulse_t = 0.0
        self.inspector_anim_t = 0.0
        self.inspector_target_t = 0.0
        self.inspector_close_btn_rect = pygame.Rect(0, 0, 0, 0)

        self.toasts: List[Dict] = []
        self.toast_duration_ms = 3500
        self.toast_animation_ms = 280
        self.toast_event_kinds: Dict[str, str] = {
            "flood_event": "warn",
            "civilian_reached": "success",
            "civilian_unreachable": "danger",
            "no_path_to_civilian": "danger",
            "simulation_complete": "info",
            "challenge1_complete": "info",
            "challenge2_complete": "info",
            "challenge3_complete": "info",
            "challenge5_complete": "info",
            "mission_initialized": "info",
        }
        self.last_toast_event_idx = -1
        self.reach_animations: List[Dict] = []
        self.reach_animation_duration_ms = 1800

        self.show_help_overlay = False
        self.help_overlay_t = 0.0
        self.help_overlay_target_t = 0.0
        self.help_badge_rect = pygame.Rect(0, 0, 0, 0)
        self.help_badge_pulse_t = 0.0

        self.show_team_path = True
        self.team_path: List[Position] = []
        self.team_path_signature: Tuple = ()
        self.team_path_phase = 0.0
        self.team_path_speed_px_per_sec = 50.0

        self.is_initializing: bool = False
        self.init_thread: Optional[threading.Thread] = None
        self.init_status: str = ""
        self.init_error: Optional[str] = None
        self.init_started_at: float = 0.0
        self.init_step: int = 0
        self._needs_animation_snap: bool = False

        self.view_mode: str = "top"
        self.iso_pan_speed_px_per_sec = 360.0
        self.keys_held: Dict[int, bool] = {}

        self.buttons: List[Dict] = []
        self.slider_rect = pygame.Rect(0, 0, 0, 0)
        self.slider_handle_rect = pygame.Rect(0, 0, 0, 0)
        self.slider_dragging = False
        self.slider_min_ms = 100
        self.slider_max_ms = 4000
        self.slider_ticks_ms: List[int] = [100, 500, 1000, 1500, 2000, 2500, 3000, 4000]
        self.slider_snap_threshold_ms = 80
        self.last_reach_event_idx_internal = -1
        self._init_buttons()

    def _text(self, text: str, font: pygame.font.Font, color: Tuple[int, int, int]) -> pygame.Surface:
        key = (text, id(font), color)
        cached = self.text_cache.get(key)
        if cached is None:
            cached = font.render(text, True, color)
            self.text_cache[key] = cached
        return cached

    def _cell_icon_px(self) -> int:
        return max(10, min(self.cell_size - 6, 56))

    def _blit_sprite_centered(self, surf: pygame.Surface, center: Tuple[int, int]) -> None:
        rect = surf.get_rect(center=center)
        self.screen.blit(surf, rect.topleft)

    def _compute_cell_size(self) -> int:
        usable_w = GRID_AREA_W - 2 * GRID_PAD
        usable_h = GRID_AREA_H - 2 * GRID_PAD - 30
        base = min(usable_w // self.cols, usable_h // self.rows)
        return max(14, int(base * self.zoom_level))

    def _init_buttons(self) -> None:
        x = PANEL_X + 16
        y = WINDOW_H - 320
        bw = 150
        bh = 28
        gap = 6

        self.buttons = [
            {"label": "Initialize", "rect": pygame.Rect(x, y, bw, bh), "action": "init"},
            {"label": "Play / Pause", "rect": pygame.Rect(x + bw + gap, y, bw, bh), "action": "play"},
            {"label": "Step", "rect": pygame.Rect(x, y + bh + gap, bw, bh), "action": "step"},
            {"label": "Reset", "rect": pygame.Rect(x + bw + gap, y + bh + gap, bw, bh), "action": "reset"},
            {"label": "Toggle Roads", "rect": pygame.Rect(x, y + 2 * (bh + gap), bw, bh), "action": "toggle_roads"},
            {"label": "Toggle Coverage", "rect": pygame.Rect(x + bw + gap, y + 2 * (bh + gap), bw, bh), "action": "toggle_cov"},
            {"label": "Toggle Risk Map", "rect": pygame.Rect(x, y + 3 * (bh + gap), bw, bh), "action": "toggle_risk"},
            {"label": "Toggle 3D View", "rect": pygame.Rect(x + bw + gap, y + 3 * (bh + gap), bw, bh), "action": "toggle_view"},
            {"label": "Zoom -", "rect": pygame.Rect(x, y + 4 * (bh + gap), bw, bh), "action": "zoom_out"},
            {"label": "Zoom +", "rect": pygame.Rect(x + bw + gap, y + 4 * (bh + gap), bw, bh), "action": "zoom_in"},
            {"label": "Quit", "rect": pygame.Rect(x, y + 5 * (bh + gap), 2 * bw + gap, bh), "action": "quit"},
        ]

        slider_y = y + 6 * (bh + gap) + 12
        self.slider_rect = pygame.Rect(x, slider_y, 2 * bw + gap, 8)
        self._update_slider_handle()

    def _update_slider_handle(self) -> None:
        ratio = (self.play_interval_ms - self.slider_min_ms) / max(1, (self.slider_max_ms - self.slider_min_ms))
        ratio = max(0.0, min(1.0, ratio))
        hx = int(self.slider_rect.x + ratio * self.slider_rect.w)
        self.slider_handle_rect = pygame.Rect(hx - 7, self.slider_rect.y - 6, 14, 20)

    def _set_speed_from_mouse(self, mouse_x: int) -> None:
        ratio = (mouse_x - self.slider_rect.x) / max(1, self.slider_rect.w)
        ratio = max(0.0, min(1.0, ratio))
        self.play_interval_ms = int(self.slider_min_ms + ratio * (self.slider_max_ms - self.slider_min_ms))
        self._update_slider_handle()

    def initialize_simulation(self) -> None:
        if self.simulation_initialized or self.is_initializing:
            return
        self.is_initializing = True
        self.init_status = "Preparing..."
        self.init_error = None
        self.init_started_at = time.time()
        self.init_thread = threading.Thread(target=self._init_worker, daemon=True)
        self.init_thread.start()

    def _init_worker(self) -> None:
        try:
            self.init_step = 1
            self.init_status = "Challenge 1: Layout planning (CSP)..."
            if not self.simulation.run_challenge1():
                self.init_error = "Challenge 1 layout failed."
                return
            self._needs_animation_snap = True
            time.sleep(0.8)

            self.init_step = 2
            self.init_status = "Challenge 2: Road network optimization..."
            if not self.simulation.run_challenge2():
                self.init_error = "Challenge 2 road network failed."
                return
            self.show_roads = True
            self._needs_animation_snap = True
            time.sleep(0.8)

            self.init_step = 3
            self.init_status = "Challenge 5: Crime risk pipeline..."
            self.simulation.run_challenge5(step=0)
            self.show_risk_heatmap = True
            self._needs_animation_snap = True
            time.sleep(1.0)
            self.show_risk_heatmap = False

            self.init_step = 4
            self.init_status = "Challenge 3: Ambulance placement (GA)..."
            self.simulation.run_challenge3(step=0)
            self.show_ambulance_coverage = True
            self._needs_animation_snap = True
            time.sleep(0.8)
            self.show_ambulance_coverage = False

            self.init_step = 5
            self.init_status = "Mission setup (Challenge 4 router)..."
            self.simulation.initialize_mission()
            self.current_step = 0
            self._needs_animation_snap = True
            time.sleep(0.5)

            self.simulation_initialized = True
            self.init_status = "Ready."
        except Exception as exc:
            self.init_error = f"Initialization error: {exc}"
        finally:
            self.is_initializing = False

    def reset_simulation(self) -> None:
        seed = self.simulation.seed
        self.simulation = CityMindSimulation(rows=self.rows, cols=self.cols, seed=seed)
        self.simulation_initialized = False
        self.current_step = 0
        self.is_playing = False
        self.selected_cell = None
        self.team_render_pos = None
        self.amb_render_positions = []
        self.flood_animations = []
        self.previous_blocked_edges = set()
        self.coverage_pulse_t = 0.0
        self.log_scroll_offset = 0
        self.event_first_seen = {}
        self.text_cache.clear()
        self.pan_offset_x = 0.0
        self.pan_offset_y = 0.0
        self.is_panning = False
        self.zoom_target = 1.0
        self.zoom_level = 1.0
        self.cell_size = self._compute_cell_size()
        self.toasts = []
        self.last_toast_event_idx = -1
        self.team_path = []
        self.team_path_signature = ()
        self.team_path_phase = 0.0

    def step_once(self) -> None:
        if not self.simulation_initialized:
            self.initialize_simulation()
            return
        if self.current_step >= self.max_steps:
            return
        self.current_step += 1
        self.simulation.step_simulation(self.current_step)
        if self.current_step >= self.max_steps:
            self.simulation.log(
                self.current_step,
                "simulation_complete",
                {
                    "civilians_reached": self.simulation.civilian_index,
                    "total_civilians": len(self.simulation.civilians_in_order),
                },
            )

    def _cell_rect(self, p: Position) -> pygame.Rect:
        r, c = p
        x = self.grid_origin[0] + self.pan_offset_x + c * self.cell_size
        y = self.grid_origin[1] + self.pan_offset_y + r * self.cell_size
        return pygame.Rect(int(x), int(y), self.cell_size, self.cell_size)

    def _grid_to_pixel(self, rc: Tuple[float, float]) -> Tuple[int, int]:
        r, c = rc
        x = self.grid_origin[0] + self.pan_offset_x + c * self.cell_size + self.cell_size / 2
        y = self.grid_origin[1] + self.pan_offset_y + r * self.cell_size + self.cell_size / 2
        return (int(x), int(y))

    def _hit_cell(self, mx: int, my: int) -> Optional[Position]:
        if self.view_mode == "iso":
            return self._iso_hit_cell(mx, my)
        gx = mx - self.grid_origin[0] - self.pan_offset_x
        gy = my - self.grid_origin[1] - self.pan_offset_y
        if gx < 0 or gy < 0:
            return None
        c = int(gx // self.cell_size)
        r = int(gy // self.cell_size)
        if 0 <= r < self.rows and 0 <= c < self.cols:
            return (r, c)
        return None

    def _clamp_pan(self) -> None:
        if self.view_mode == "iso":
            tw, th = self._iso_tile_size()
            grid_w = int((self.rows + self.cols) * (tw / 2))
            grid_h = int((self.rows + self.cols) * (th / 2)) + 6 * th
        else:
            grid_w = self.cols * self.cell_size
            grid_h = self.rows * self.cell_size
        usable_w = GRID_AREA_W - 2 * GRID_PAD
        usable_h = GRID_AREA_H - 2 * GRID_PAD - 30
        margin_x = max(80, self.cell_size * 2)
        margin_y = max(80, self.cell_size * 2)
        if grid_w >= usable_w:
            max_x = float(margin_x)
            min_x = float(usable_w - grid_w - margin_x)
        else:
            max_x = float(margin_x)
            min_x = float(-margin_x)
        if grid_h >= usable_h:
            max_y = float(margin_y)
            min_y = float(usable_h - grid_h - margin_y)
        else:
            max_y = float(margin_y)
            min_y = float(-margin_y)
        self.pan_offset_x = max(min_x, min(self.pan_offset_x, max_x))
        self.pan_offset_y = max(min_y, min(self.pan_offset_y, max_y))

    def _zoom_toward_cursor(self, delta: float, mx: int, my: int) -> None:
        old_target = self.zoom_target
        new_target = max(0.5, min(2.5, round(old_target + delta, 4)))
        if abs(new_target - old_target) < 1e-6:
            return
        ratio = new_target / old_target
        if self.view_mode == "iso":
            ox, oy = self._iso_origin()
            anchor_x = ox + self.pan_offset_x
            anchor_y = oy + self.pan_offset_y
        else:
            anchor_x = self.grid_origin[0] + self.pan_offset_x
            anchor_y = self.grid_origin[1] + self.pan_offset_y
        self.pan_offset_x += (anchor_x - mx) * (ratio - 1.0)
        self.pan_offset_y += (anchor_y - my) * (ratio - 1.0)
        self.zoom_target = new_target
        self._clamp_pan()

    def _iso_tile_size(self) -> Tuple[int, int]:
        tw = max(10, int(self.cell_size))
        th = max(5, tw // 2)
        return tw, th

    def _iso_origin(self) -> Tuple[float, float]:
        tw, th = self._iso_tile_size()
        diamond_w = (self.rows + self.cols) * (tw / 2)
        diamond_h = (self.rows + self.cols) * (th / 2)
        extra_top = 6 * th
        grid_w = GRID_AREA_W - 2 * GRID_PAD
        grid_h = GRID_AREA_H - 2 * GRID_PAD - 30 - 8
        bbox_left = GRID_PAD + (grid_w - diamond_w) / 2
        diamond_top = GRID_PAD + 24 + (grid_h - (diamond_h + extra_top)) / 2 + extra_top
        origin_x = bbox_left + self.rows * (tw / 2)
        origin_y = diamond_top + (th / 2)
        return (origin_x, origin_y)

    def _iso_project(self, r: float, c: float, h_offset: float = 0.0) -> Tuple[int, int]:
        tw, th = self._iso_tile_size()
        ox, oy = self._iso_origin()
        x = (c - r) * (tw / 2.0) + ox + self.pan_offset_x
        y = (c + r) * (th / 2.0) + oy + self.pan_offset_y - h_offset
        return (int(x), int(y))

    def _iso_cell_diamond(self, r: int, c: int) -> List[Tuple[int, int]]:
        cx, cy = self._iso_project(r, c)
        tw, th = self._iso_tile_size()
        hw = tw // 2
        hh = th // 2
        return [
            (cx, cy - hh),
            (cx + hw, cy),
            (cx, cy + hh),
            (cx - hw, cy),
        ]

    def _iso_hit_cell(self, mx: int, my: int) -> Optional[Position]:
        tw, th = self._iso_tile_size()
        ox, oy = self._iso_origin()
        x = mx - ox - self.pan_offset_x
        y = my - oy - self.pan_offset_y
        if tw <= 0 or th <= 0:
            return None
        c_f = x / tw + y / th
        r_f = y / th - x / tw
        rr = int(round(r_f))
        cc = int(round(c_f))
        if 0 <= rr < self.rows and 0 <= cc < self.cols:
            cx, cy = self._iso_project(rr, cc)
            dx = mx - cx
            dy = my - cy
            if abs(dx) / max(1, tw / 2) + abs(dy) / max(1, th / 2) <= 1.05:
                return (rr, cc)
        return None

    def _tint(self, color: Tuple[int, int, int], factor: float) -> Tuple[int, int, int]:
        return (
            max(0, min(255, int(color[0] * factor))),
            max(0, min(255, int(color[1] * factor))),
            max(0, min(255, int(color[2] * factor))),
        )

    def _lerp_color(self, a: Tuple[int, int, int], b: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
        t = max(0.0, min(1.0, t))
        return (
            int(a[0] + (b[0] - a[0]) * t),
            int(a[1] + (b[1] - a[1]) * t),
            int(a[2] + (b[2] - a[2]) * t),
        )

    def _iso_building_height_units(self, location_type: str) -> int:
        return {
            "Hospital": 5,
            "Power Plant": 4,
            "School": 3,
            "Industrial": 2,
            "Residential": 2,
            "Ambulance Depot": 2,
        }.get(location_type, 0)

    def _iso_draw_ground_tile(self, p: Position) -> None:
        node = self.simulation.graph.nodes[p]
        loc = node.location_type
        is_road_cell = node.accessible and self._iso_building_height_units(loc) == 0
        if is_road_cell:
            base = (220, 224, 234)
        elif loc == "Empty":
            base = (228, 232, 240)
        elif not node.accessible:
            base = (180, 188, 200)
        else:
            base = self._tint(LOCATION_COLOR.get(loc, (210, 215, 225)), 1.45)
            base = self._lerp_color(base, (235, 240, 248), 0.4)
        if (p[0] + p[1]) % 2 == 0:
            base = self._tint(base, 1.04)

        if self.show_risk_heatmap:
            risk_color = RISK_COLOR.get(node.risk_level, (200, 200, 200))
            base = self._lerp_color(base, risk_color, 0.55)

        diamond = self._iso_cell_diamond(p[0], p[1])
        pygame.draw.polygon(self.screen, base, diamond)
        pygame.draw.polygon(self.screen, THEME["grid_line"], diamond, 1)

        if not node.accessible:
            tw, th = self._iso_tile_size()
            cx, cy = self._iso_project(p[0], p[1])
            pygame.draw.line(self.screen, (90, 90, 90), (cx - tw // 4, cy), (cx + tw // 4, cy), 2)
            pygame.draw.line(self.screen, (90, 90, 90), (cx, cy - th // 4), (cx, cy + th // 4), 2)

    def _iso_draw_road_segment(self, u: Position, v: Position, color: Tuple[int, int, int], width: int) -> None:
        ax, ay = self._iso_project(u[0], u[1])
        bx, by = self._iso_project(v[0], v[1])
        pygame.draw.line(self.screen, color, (ax, ay), (bx, by), width)

    def _iso_draw_roads(self) -> None:
        if not self.show_roads:
            return
        for k, edge in self.simulation.graph.edges.items():
            if not edge.passable:
                continue
            color = (78, 84, 100) if edge.base_cost == 1.0 else (165, 170, 188)
            self._iso_draw_road_segment(edge.u, edge.v, color, 3)
        for k, edge in self.simulation.graph.edges.items():
            if edge.passable:
                continue
            self._iso_draw_road_segment(edge.u, edge.v, THEME["accent_danger"], 2)

    def _iso_draw_building(self, p: Position) -> None:
        node = self.simulation.graph.nodes[p]
        if not node.accessible:
            return
        height_units = self._iso_building_height_units(node.location_type)
        if height_units <= 0:
            return
        tw, th = self._iso_tile_size()
        hw = tw // 2
        hh = th // 2
        h_px = max(10, height_units * th)
        cx, cy = self._iso_project(p[0], p[1])

        inset = max(2, tw // 12)
        ihw = max(2, hw - inset)
        ihh = max(1, hh - max(1, inset // 2))

        bot_top = (cx, cy - ihh)
        bot_right = (cx + ihw, cy)
        bot_bot = (cx, cy + ihh)
        bot_left = (cx - ihw, cy)
        top_top = (cx, cy - ihh - h_px)
        top_right = (cx + ihw, cy - h_px)
        top_bot = (cx, cy + ihh - h_px)
        top_left = (cx - ihw, cy - h_px)

        base_color = LOCATION_COLOR.get(node.location_type, (160, 164, 175))
        right_face = self._tint(base_color, 0.78)
        left_face = self._tint(base_color, 0.55)
        top_face = self._tint(base_color, 1.12)

        shadow = pygame.Surface((tw + 4, th + 2), pygame.SRCALPHA)
        pygame.draw.ellipse(shadow, (0, 0, 0, 60), shadow.get_rect())
        self.screen.blit(shadow, (cx - (tw + 4) // 2, cy + ihh - 2))

        pygame.draw.polygon(self.screen, right_face, [bot_right, bot_bot, top_bot, top_right])
        pygame.draw.polygon(self.screen, (40, 44, 60), [bot_right, bot_bot, top_bot, top_right], 1)

        pygame.draw.polygon(self.screen, left_face, [bot_left, bot_bot, top_bot, top_left])
        pygame.draw.polygon(self.screen, (40, 44, 60), [bot_left, bot_bot, top_bot, top_left], 1)

        pygame.draw.polygon(self.screen, top_face, [top_top, top_right, top_bot, top_left])
        pygame.draw.polygon(self.screen, (40, 44, 60), [top_top, top_right, top_bot, top_left], 1)

        for i in range(1, max(1, height_units // 2)):
            yo = int(i * (h_px / max(1, height_units // 2 + 1)))
            pygame.draw.line(self.screen, self._tint(base_color, 0.5), (bot_left[0] + 2, cy - yo), (bot_bot[0] - 1, cy + ihh - 1 - yo), 1)
            pygame.draw.line(self.screen, self._tint(base_color, 0.6), (bot_bot[0] + 1, cy + ihh - 1 - yo), (bot_right[0] - 2, cy - yo), 1)

        self._iso_draw_roof_emblem(node.location_type, cx, cy - h_px, tw, th)

    def _iso_draw_roof_emblem(self, location_type: str, cx: int, cy: int, tw: int, th: int) -> None:
        size = max(8, tw // 2)
        if location_type == "Hospital":
            arm = max(2, size // 4)
            length = max(4, size // 2)
            pygame.draw.rect(self.screen, (255, 255, 255), pygame.Rect(cx - length, cy - arm // 2, length * 2, arm))
            pygame.draw.rect(self.screen, (255, 255, 255), pygame.Rect(cx - arm // 2, cy - length, arm, length * 2))
            pygame.draw.rect(self.screen, (220, 60, 60), pygame.Rect(cx - length + 1, cy - arm // 2 + 1, length * 2 - 2, max(1, arm - 2)))
            pygame.draw.rect(self.screen, (220, 60, 60), pygame.Rect(cx - arm // 2 + 1, cy - length + 1, max(1, arm - 2), length * 2 - 2))
        elif location_type == "School":
            label = self.font_bold.render("S", True, (255, 255, 255))
            self.screen.blit(label, label.get_rect(center=(cx, cy - 1)))
        elif location_type == "Industrial":
            stack_w = max(2, tw // 10)
            stack_h = max(6, th)
            for off in (-tw // 6, tw // 8):
                pygame.draw.rect(self.screen, (90, 90, 100), pygame.Rect(cx + off - stack_w // 2, cy - stack_h, stack_w, stack_h))
                pygame.draw.circle(self.screen, (210, 210, 220, 170), (cx + off, cy - stack_h - 3), max(2, stack_w))
        elif location_type == "Power Plant":
            pts = [(cx - 4, cy + 4), (cx, cy - 6), (cx - 1, cy - 1), (cx + 4, cy - 1), (cx, cy + 8), (cx + 1, cy + 1), (cx - 4, cy + 1)]
            pygame.draw.polygon(self.screen, (255, 224, 90), pts)
            pygame.draw.polygon(self.screen, (180, 140, 30), pts, 1)
        elif location_type == "Residential":
            roof = [(cx - tw // 5, cy + 2), (cx, cy - max(4, th)), (cx + tw // 5, cy + 2)]
            pygame.draw.polygon(self.screen, (185, 90, 60), roof)
            pygame.draw.polygon(self.screen, (90, 50, 30), roof, 1)
        elif location_type == "Ambulance Depot":
            label = self.font_small.render("AD", True, (255, 255, 255))
            self.screen.blit(label, label.get_rect(center=(cx, cy - 1)))

    def _iso_draw_ambulance_coverage(self) -> None:
        if not self.show_ambulance_coverage:
            return
        if not self.amb_render_positions:
            return
        tw, th = self._iso_tile_size()
        max_radius = max(8, int(tw * 2.4))
        base_radius = max(4, int(tw * 0.6))
        surf = self.overlay_surface
        surf.fill((0, 0, 0, 0))
        for amb in self.amb_render_positions:
            cx, cy = self._iso_project(amb[0], amb[1])
            ellipse_rect = pygame.Rect(cx - max_radius, cy - max_radius // 2, max_radius * 2, max_radius)
            pygame.draw.ellipse(surf, (255, 140, 0, 28), ellipse_rect)
            pygame.draw.ellipse(surf, (255, 140, 0, 80), ellipse_rect, 1)
            for i in range(self.coverage_ring_count):
                phase = ((self.coverage_pulse_t / self.coverage_pulse_period_sec) + i / self.coverage_ring_count) % 1.0
                radius = int(base_radius + phase * (max_radius - base_radius))
                alpha = int(220 * (1.0 - phase))
                if radius <= 0 or alpha <= 0:
                    continue
                rr = pygame.Rect(cx - radius, cy - radius // 2, radius * 2, max(2, radius))
                pygame.draw.ellipse(surf, (255, 140, 0, alpha), rr, 2)
        self.screen.blit(surf, (0, 0))

    def _iso_draw_flood_animations(self) -> None:
        if not self.flood_animations:
            return
        now = pygame.time.get_ticks()
        surf = self.overlay_surface
        surf.fill((0, 0, 0, 0))
        tw, th = self._iso_tile_size()
        max_radius = max(6, int(tw * 1.4))
        for anim in self.flood_animations:
            edge = self.simulation.graph.edges.get(anim["edge_key"])
            if edge is None:
                continue
            ax, ay = self._iso_project(edge.u[0], edge.u[1])
            bx, by = self._iso_project(edge.v[0], edge.v[1])
            mid = ((ax + bx) // 2, (ay + by) // 2)
            elapsed = now - anim["started_at"]
            progress = max(0.0, min(1.0, elapsed / self.flood_animation_duration_ms))
            radius = int(max(2, tw * 0.2) + progress * max_radius)
            alpha = int(220 * (1.0 - progress))
            if alpha <= 0 or radius <= 0:
                continue
            rect = pygame.Rect(mid[0] - radius, mid[1] - radius // 2, radius * 2, max(2, radius))
            pygame.draw.ellipse(surf, (60, 130, 255, alpha), rect, 2)
            pygame.draw.line(self.screen, (60, 130, 255), (ax, ay), (bx, by), 2)
        self.screen.blit(surf, (0, 0))

    def _iso_draw_team_path(self) -> None:
        if not self.show_team_path:
            return
        if not self.team_path or len(self.team_path) < 2:
            return
        points: List[Tuple[int, int]] = []
        if self.team_render_pos is not None:
            points.append(self._iso_project(self.team_render_pos[0], self.team_render_pos[1]))
        else:
            points.append(self._iso_project(self.team_path[0][0], self.team_path[0][1]))
        for p in self.team_path[1:]:
            points.append(self._iso_project(p[0], p[1]))

        surf = self.overlay_surface
        surf.fill((0, 0, 0, 0))
        for i in range(len(points) - 1):
            pygame.draw.line(surf, (74, 120, 255, 55), points[i], points[i + 1], max(5, self.cell_size // 6))

        dash_len = float(max(8, self.cell_size // 2))
        gap_len = float(max(6, self.cell_size // 3))
        self._draw_dashed_polyline(
            surf,
            points,
            (74, 120, 255, 230),
            max(2, self.cell_size // 10),
            dash_len,
            gap_len,
            self.team_path_phase,
        )

        target_pos = self.team_path[-1]
        tx, ty = self._iso_project(float(target_pos[0]), float(target_pos[1]))
        pulse = (math.sin(self.selection_pulse_t * 2 * math.pi / 1.4) + 1.0) / 2.0
        ring_radius = max(8, int(self.cell_size * 0.55)) + int(pulse * 5)
        ring_alpha = int(140 + 70 * pulse)
        rr = pygame.Rect(tx - ring_radius, ty - ring_radius // 2, ring_radius * 2, max(2, ring_radius))
        pygame.draw.ellipse(surf, (74, 120, 255, ring_alpha), rr, 2)
        self.screen.blit(surf, (0, 0))

    def _iso_draw_agent_shadow(self, cx: int, cy: int, w: int) -> None:
        shadow = pygame.Surface((w + 6, w // 2 + 4), pygame.SRCALPHA)
        pygame.draw.ellipse(shadow, (0, 0, 0, 75), shadow.get_rect())
        self.screen.blit(shadow, (cx - shadow.get_width() // 2, cy - shadow.get_height() // 2 + 2))

    def _iso_draw_team(self) -> None:
        if self.team_render_pos is None:
            return
        cx, cy = self._iso_project(self.team_render_pos[0], self.team_render_pos[1])
        px = max(14, min(self.cell_size + 6, 56))
        h_lift = max(0, self._iso_tile_size()[1] // 2)
        self._iso_draw_agent_shadow(cx, cy, px)
        spr = self.sprites.get("team", px)
        rect = spr.get_rect(midbottom=(cx, cy - 2 - h_lift // 4))
        self.screen.blit(spr, rect.topleft)

    def _iso_draw_ambulances(self) -> None:
        px = max(14, min(self.cell_size + 6, 56))
        for amb in self.amb_render_positions:
            cx, cy = self._iso_project(amb[0], amb[1])
            self._iso_draw_agent_shadow(cx, cy, px)
            spr = self.sprites.get("ambulance", px)
            rect = spr.get_rect(midbottom=(cx, cy - 2))
            self.screen.blit(spr, rect.topleft)

    def _iso_draw_civilians(self) -> None:
        px = max(12, min(self.cell_size, 50))
        for idx, civ in enumerate(self.simulation.civilians_in_order):
            cx, cy = self._iso_project(civ[0], civ[1])
            self._iso_draw_agent_shadow(cx, cy, px)
            spr = self.sprites.get("civilian", px)
            rect = spr.get_rect(midbottom=(cx, cy - 2))
            self.screen.blit(spr, rect.topleft)
            badge = max(11, min(self.cell_size // 4 + 4, 18))
            reached = idx < self.simulation.civilian_index
            badge_color = THEME["accent_success"] if reached else (220, 70, 130)
            bx = rect.right - badge - 2
            by = rect.top + 2
            badge_rect = pygame.Rect(bx, by, badge, badge)
            _draw_rounded_rect(self.screen, badge_color, badge_rect, radius=badge // 2)
            label = self.font_small.render(str(idx + 1), True, (255, 255, 255))
            self.screen.blit(label, label.get_rect(center=badge_rect.center))

    def _iso_draw_grid(self) -> None:
        cells = [(r + c, r, c) for r in range(self.rows) for c in range(self.cols)]
        cells.sort()
        for _, r, c in cells:
            self._iso_draw_ground_tile((r, c))

        if self.selected_cell is not None:
            r, c = self.selected_cell
            diamond = self._iso_cell_diamond(r, c)
            pulse = (math.sin(self.selection_pulse_t * 2 * math.pi / 1.4) + 1.0) / 2.0
            outline_w = 2 + int(pulse * 2)
            pygame.draw.polygon(self.screen, THEME["selection"], diamond, outline_w)

    def _iso_draw_buildings_and_agents(self) -> None:
        amb_lookup: Dict[Position, List[Tuple[float, float]]] = {}
        for amb in self.amb_render_positions:
            key = (int(round(amb[0])), int(round(amb[1])))
            amb_lookup.setdefault(key, []).append(amb)

        team_key = None
        if self.team_render_pos is not None:
            team_key = (int(round(self.team_render_pos[0])), int(round(self.team_render_pos[1])))

        civ_lookup: Dict[Position, List[int]] = {}
        for idx, civ in enumerate(self.simulation.civilians_in_order):
            civ_lookup.setdefault(civ, []).append(idx)

        ordered: List[Tuple[float, int, int]] = []
        for r in range(self.rows):
            for c in range(self.cols):
                ordered.append((r + c, r, c))
        ordered.sort()

        px_amb = max(14, min(self.cell_size + 6, 56))
        px_team = max(14, min(self.cell_size + 6, 56))
        px_civ = max(12, min(self.cell_size, 50))

        for _, r, c in ordered:
            self._iso_draw_building((r, c))
            cx, cy = self._iso_project(r, c)
            if (r, c) in civ_lookup:
                for idx in civ_lookup[(r, c)]:
                    self._iso_draw_agent_shadow(cx, cy, px_civ)
                    spr = self.sprites.get("civilian", px_civ)
                    rect = spr.get_rect(midbottom=(cx, cy - 2))
                    self.screen.blit(spr, rect.topleft)
                    badge = max(11, min(self.cell_size // 4 + 4, 18))
                    reached = idx < self.simulation.civilian_index
                    badge_color = THEME["accent_success"] if reached else (220, 70, 130)
                    bx = rect.right - badge - 2
                    by = rect.top + 2
                    badge_rect = pygame.Rect(bx, by, badge, badge)
                    _draw_rounded_rect(self.screen, badge_color, badge_rect, radius=badge // 2)
                    label = self.font_small.render(str(idx + 1), True, (255, 255, 255))
                    self.screen.blit(label, label.get_rect(center=badge_rect.center))
            if (r, c) in amb_lookup:
                for amb in amb_lookup[(r, c)]:
                    acx, acy = self._iso_project(amb[0], amb[1])
                    self._iso_draw_agent_shadow(acx, acy, px_amb)
                    spr = self.sprites.get("ambulance", px_amb)
                    rect = spr.get_rect(midbottom=(acx, acy - 2))
                    self.screen.blit(spr, rect.topleft)
            if team_key is not None and team_key == (r, c) and self.team_render_pos is not None:
                tcx, tcy = self._iso_project(self.team_render_pos[0], self.team_render_pos[1])
                self._iso_draw_agent_shadow(tcx, tcy, px_team)
                spr = self.sprites.get("team", px_team)
                rect = spr.get_rect(midbottom=(tcx, tcy - 2))
                self.screen.blit(spr, rect.topleft)

    def _draw_iso_scene(self) -> None:
        self._iso_draw_grid()
        self._iso_draw_roads()
        self._iso_draw_ambulance_coverage()
        self._iso_draw_flood_animations()
        self._iso_draw_team_path()
        self._iso_draw_buildings_and_agents()

    def _move_toward(self, current: Tuple[float, float], target: Tuple[float, float], max_step: float) -> Tuple[float, float]:
        dx = target[0] - current[0]
        dy = target[1] - current[1]
        dist = math.sqrt(dx * dx + dy * dy)
        if dist <= max_step or dist < 0.0005:
            return target
        return (current[0] + (dx / dist) * max_step, current[1] + (dy / dist) * max_step)

    def _snap_animation_to_state(self) -> None:
        if self.simulation.team_position is not None:
            self.team_render_pos = (float(self.simulation.team_position[0]), float(self.simulation.team_position[1]))
        self.amb_render_positions = [
            (float(p[0]), float(p[1])) for p in self.simulation.ambulance_positions
        ]
        self.previous_blocked_edges = {
            k for k, e in self.simulation.graph.edges.items() if not e.passable
        }
        self.flood_animations = []

    def _update_animations(self, dt_seconds: float) -> None:
        if self.simulation.team_position is not None:
            target = (float(self.simulation.team_position[0]), float(self.simulation.team_position[1]))
            if self.team_render_pos is None:
                self.team_render_pos = target
            else:
                self.team_render_pos = self._move_toward(
                    self.team_render_pos,
                    target,
                    dt_seconds * self.team_speed_cells_per_sec,
                )

        targets = [(float(p[0]), float(p[1])) for p in self.simulation.ambulance_positions]
        while len(self.amb_render_positions) < len(targets):
            self.amb_render_positions.append(targets[len(self.amb_render_positions)])
        while len(self.amb_render_positions) > len(targets):
            self.amb_render_positions.pop()
        for i, t in enumerate(targets):
            self.amb_render_positions[i] = self._move_toward(
                self.amb_render_positions[i],
                t,
                dt_seconds * self.amb_speed_cells_per_sec,
            )

        self.coverage_pulse_t = (self.coverage_pulse_t + dt_seconds) % (self.coverage_pulse_period_sec * 10.0)
        self.selection_pulse_t = (self.selection_pulse_t + dt_seconds) % 4.0

        keys = pygame.key.get_pressed()
        dx_keys = 0
        dy_keys = 0
        if keys[pygame.K_a]:
            dx_keys += 1
        if keys[pygame.K_d]:
            dx_keys -= 1
        if keys[pygame.K_w]:
            dy_keys += 1
        if keys[pygame.K_s]:
            dy_keys -= 1
        if dx_keys != 0 or dy_keys != 0:
            speed = self.iso_pan_speed_px_per_sec
            self.pan_offset_x += dx_keys * speed * dt_seconds
            self.pan_offset_y += dy_keys * speed * dt_seconds
            self._clamp_pan()

        zoom_diff = self.zoom_target - self.zoom_level
        if abs(zoom_diff) > 0.0005:
            self.zoom_level += zoom_diff * min(1.0, dt_seconds * self.zoom_animation_speed)
            self.cell_size = self._compute_cell_size()
            self._clamp_pan()
        elif self.zoom_level != self.zoom_target:
            self.zoom_level = self.zoom_target
            self.cell_size = self._compute_cell_size()
            self._clamp_pan()

        self.inspector_target_t = 1.0 if self.selected_cell is not None else 0.0
        ease_speed = 8.0
        diff = self.inspector_target_t - self.inspector_anim_t
        if abs(diff) > 0.001:
            self.inspector_anim_t += diff * min(1.0, dt_seconds * ease_speed)
        else:
            self.inspector_anim_t = self.inspector_target_t

        help_diff = self.help_overlay_target_t - self.help_overlay_t
        if abs(help_diff) > 0.001:
            self.help_overlay_t += help_diff * min(1.0, dt_seconds * ease_speed)
        else:
            self.help_overlay_t = self.help_overlay_target_t

        self.help_badge_pulse_t = (self.help_badge_pulse_t + dt_seconds) % 4.0

        self.team_path_phase += dt_seconds * self.team_path_speed_px_per_sec
        period = max(1.0, self._dash_period())
        if self.team_path_phase > 1e6:
            self.team_path_phase %= period

        self._compute_team_route()

        self._detect_flood_events()
        self._detect_reach_events()
        self._gc_flood_animations()
        self._gc_reach_animations()
        self._scan_for_toasts()
        self._gc_toasts()

    def _detect_flood_events(self) -> None:
        current_blocked = {k for k, e in self.simulation.graph.edges.items() if not e.passable}
        new_blocked = current_blocked - self.previous_blocked_edges
        if new_blocked:
            now = pygame.time.get_ticks()
            for k in new_blocked:
                self.flood_animations.append({"edge_key": k, "started_at": now})
        self.previous_blocked_edges = current_blocked

    def _gc_flood_animations(self) -> None:
        now = pygame.time.get_ticks()
        self.flood_animations = [
            a for a in self.flood_animations
            if now - a["started_at"] <= self.flood_animation_duration_ms
        ]

    def _detect_reach_events(self) -> None:
        for i, e in enumerate(self.simulation.event_log):
            if i <= self.last_reach_event_idx_internal:
                 continue
            if e.get("event_type") == "civilian_reached":
                pos = e.get("details", {}).get("civilian")
                if pos:
                    self.reach_animations.append({"pos": pos, "started_at": pygame.time.get_ticks()})
            self.last_reach_event_idx_internal = i

    def _gc_reach_animations(self) -> None:
        now = pygame.time.get_ticks()
        self.reach_animations = [
            a for a in self.reach_animations
            if now - a["started_at"] <= self.reach_animation_duration_ms
        ]

    def _format_toast_text(self, event: Dict) -> str:
        et = event.get("event_type", "")
        details = event.get("details", {}) or {}
        step = event.get("step")
        if et == "flood_event":
            edges = details.get("blocked_edges", details.get("edge"))
            return f"Step {step}: Flood blocked roads"
        if et == "civilian_reached":
            cid = details.get("civilian_index")
            if cid is None:
                cid = details.get("index")
            return f"Step {step}: Civilian reached" + (f" (#{cid + 1})" if isinstance(cid, int) else "")
        if et == "civilian_unreachable":
            cid = details.get("civilian_index", details.get("index"))
            return f"Step {step}: Civilian unreachable" + (f" (#{cid + 1})" if isinstance(cid, int) else "")
        if et == "no_path_to_civilian":
            return f"Step {step}: No path to civilian"
        if et == "simulation_complete":
            reached = details.get("civilians_reached", "?")
            total = details.get("total_civilians", "?")
            return f"Mission complete: {reached}/{total}"
        if et == "mission_initialized":
            return "Mission initialized"
        if et.startswith("challenge") and et.endswith("_complete"):
            num = et.replace("challenge", "").replace("_complete", "")
            return f"Challenge {num} complete"
        return f"Step {step}: {et}"

    def _scan_for_toasts(self) -> None:
        now = pygame.time.get_ticks()
        for i, e in enumerate(self.simulation.event_log):
            if i <= self.last_toast_event_idx:
                continue
            kind = self.toast_event_kinds.get(e.get("event_type", ""))
            if kind is not None:
                self.toasts.append(
                    {
                        "text": self._format_toast_text(e),
                        "kind": kind,
                        "started_at": now,
                    }
                )
            self.last_toast_event_idx = i
        if len(self.toasts) > 6:
            self.toasts = self.toasts[-6:]

    def _gc_toasts(self) -> None:
        now = pygame.time.get_ticks()
        self.toasts = [
            t for t in self.toasts
            if now - t["started_at"] < self.toast_duration_ms
        ]

    def _toast_color(self, kind: str) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
        if kind == "success":
            return (THEME["accent_success"], (240, 252, 244))
        if kind == "warn":
            return (THEME["accent_warning"], (255, 248, 232))
        if kind == "danger":
            return (THEME["accent_danger"], (255, 240, 240))
        return (THEME["accent_primary"], (240, 244, 255))

    def _draw_toasts(self) -> None:
        if not self.toasts:
            return
        now = pygame.time.get_ticks()
        toast_w = 280
        toast_h = 36
        spacing = 8
        right_anchor = GRID_AREA_W - 16
        top_anchor = 38
        offscreen_offset = toast_w + 30

        for i, toast in enumerate(self.toasts):
            elapsed = now - toast["started_at"]
            slide_t = max(0.0, min(1.0, elapsed / max(1, self.toast_animation_ms)))
            slide_e = 1.0 - (1.0 - slide_t) ** 3
            remaining = self.toast_duration_ms - elapsed
            fade_t = max(0.0, min(1.0, remaining / max(1, self.toast_animation_ms)))
            alpha = int(255 * fade_t)
            if alpha <= 0:
                continue

            slide_x = int((1.0 - slide_e) * offscreen_offset)
            tx = right_anchor - toast_w + slide_x
            ty = top_anchor + i * (toast_h + spacing)

            accent, bg = self._toast_color(toast["kind"])
            surf = pygame.Surface((toast_w, toast_h), pygame.SRCALPHA)
            _draw_rounded_rect(
                surf,
                bg,
                surf.get_rect(),
                radius=8,
                border=1,
                border_color=THEME["panel_border"],
            )
            accent_strip = pygame.Rect(0, 0, 4, toast_h)
            _draw_rounded_rect(surf, accent, accent_strip, radius=2)

            text_surf = self.font.render(toast["text"], True, THEME["text_primary"])
            surf.blit(text_surf, (12, (toast_h - text_surf.get_height()) // 2))

            life_progress = max(0.0, min(1.0, elapsed / max(1, self.toast_duration_ms)))
            bar_w = max(0, int((toast_w - 16) * (1.0 - life_progress)))
            bar_rect = pygame.Rect(8, toast_h - 3, bar_w, 2)
            pygame.draw.rect(surf, accent, bar_rect, border_radius=1)

            if alpha < 255:
                surf.set_alpha(alpha)
            self.screen.blit(surf, (tx, ty))

    def _draw_help_badge(self) -> None:
        size = 22
        margin = 12
        bx = GRID_AREA_W - size - margin
        by = GRID_AREA_H - 26 - size - 8
        self.help_badge_rect = pygame.Rect(bx, by, size, size)

        pulse = (math.sin(self.help_badge_pulse_t * 2 * math.pi / 2.0) + 1.0) / 2.0
        bg = THEME["accent_primary_hover"] if pulse > 0.5 else THEME["accent_primary"]
        _draw_rounded_rect(self.screen, bg, self.help_badge_rect, radius=size // 2)
        text = self.font_bold.render("?", True, (255, 255, 255))
        self.screen.blit(text, text.get_rect(center=self.help_badge_rect.center))

    def _draw_help_overlay(self) -> None:
        if self.help_overlay_t <= 0.001:
            return
        dim = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
        dim.fill((0, 0, 0, int(150 * self.help_overlay_t)))
        self.screen.blit(dim, (0, 0))

        w = 480
        h = 380
        cx = (WINDOW_W - w) // 2
        cy = (WINDOW_H - h) // 2
        offset = int((1.0 - self.help_overlay_t) * 16)
        panel_rect = pygame.Rect(cx, cy - offset, w, h)

        panel_surf = pygame.Surface((w, h), pygame.SRCALPHA)
        _draw_rounded_rect(
            panel_surf,
            (255, 255, 255),
            panel_surf.get_rect(),
            radius=14,
            border=1,
            border_color=THEME["panel_border"],
        )

        title = self.font_bold.render("Keyboard & Mouse Shortcuts", True, THEME["text_primary"])
        panel_surf.blit(title, (24, 18))
        hint = self.font_small.render("Press Esc, ?, or F1 to close", True, THEME["text_muted"])
        panel_surf.blit(hint, (w - hint.get_width() - 24, 22))

        shortcuts: List[Tuple[str, str]] = [
            ("Space", "Play / Pause simulation"),
            ("Right Arrow", "Step forward"),
            ("R", "Toggle road overlay"),
            ("C", "Toggle ambulance coverage"),
            ("H", "Toggle risk heatmap"),
            ("P", "Toggle team route"),
            ("V", "Toggle 2D / 3D Iso view"),
            ("W A S D", "Pan camera (hold)"),
            ("Home", "Recenter camera & reset zoom"),
            ("+ / =", "Zoom in"),
            ("-", "Zoom out"),
            ("Mouse Wheel (grid)", "Zoom toward cursor"),
            ("Middle / Right Drag", "Pan view"),
            ("Mouse Wheel (log)", "Scroll event log"),
            ("Left-click cell", "Open cell inspector"),
            ("? or F1", "Toggle this help"),
            ("Esc", "Close overlays / Quit"),
        ]
        ly = 60
        key_x = 28
        desc_x = 200
        for key, desc in shortcuts:
            key_surf = self.font.render(key, True, THEME["text_primary"])
            desc_surf = self.font_small.render(desc, True, THEME["text_muted"])
            panel_surf.blit(key_surf, (key_x, ly))
            panel_surf.blit(desc_surf, (desc_x, ly + 2))
            ly += 22

        if self.help_overlay_t < 1.0:
            panel_surf.set_alpha(int(255 * self.help_overlay_t))
        self.screen.blit(panel_surf, panel_rect.topleft)

    def _draw_grid(self) -> None:
        icon_px = self._cell_icon_px()
        for p, node in self.simulation.graph.nodes.items():
            rect = self._cell_rect(p)
            base_color = LOCATION_COLOR.get(node.location_type, THEME["bg"])
            _draw_rounded_rect(self.screen, base_color, rect, radius=4)

            sk = location_type_to_sprite_key(node.location_type)
            spr = self.sprites.get(sk, icon_px)
            self._blit_sprite_centered(spr, rect.center)

            if self.show_risk_heatmap:
                rc = RISK_COLOR.get(node.risk_level, (200, 200, 200))
                overlay = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
                overlay.fill((*rc, 110))
                self.screen.blit(overlay, rect.topleft)

            if not node.accessible:
                pygame.draw.line(self.screen, (90, 90, 90), rect.topleft, rect.bottomright, 2)
                pygame.draw.line(self.screen, (90, 90, 90), rect.topright, rect.bottomleft, 2)

            pygame.draw.rect(self.screen, THEME["grid_line"], rect, 1, border_radius=4)

        if self.selected_cell is not None:
            rect = self._cell_rect(self.selected_cell)
            pulse = (math.sin(self.selection_pulse_t * 2 * math.pi / 1.4) + 1.0) / 2.0
            halo_alpha = int(80 + 100 * pulse)
            halo_rect = rect.inflate(8, 8)
            halo_surf = pygame.Surface((halo_rect.w, halo_rect.h), pygame.SRCALPHA)
            _draw_rounded_rect(halo_surf, (255, 196, 0, halo_alpha), halo_surf.get_rect(), radius=8)
            self.screen.blit(halo_surf, halo_rect.topleft)
            pygame.draw.rect(self.screen, THEME["selection"], rect, 3, border_radius=4)

    def _draw_roads(self) -> None:
        if not self.show_roads:
            return
        for k, edge in self.simulation.graph.edges.items():
            if not edge.passable:
                continue
            ra = self._cell_rect(edge.u).center
            rb = self._cell_rect(edge.v).center
            color = (64, 70, 90) if edge.base_cost == 1.0 else (170, 175, 195)
            pygame.draw.line(self.screen, color, ra, rb, 3)
        for k, edge in self.simulation.graph.edges.items():
            if edge.passable:
                continue
            ra = self._cell_rect(edge.u).center
            rb = self._cell_rect(edge.v).center
            pygame.draw.line(self.screen, THEME["accent_danger"], ra, rb, 2)

    def _draw_ambulance_coverage(self) -> None:
        if not self.show_ambulance_coverage:
            return
        if not self.amb_render_positions:
            return

        max_radius = max(8, int(self.cell_size * 2.4))
        base_radius = max(4, int(self.cell_size * 0.6))
        surf = self.overlay_surface
        surf.fill((0, 0, 0, 0))
        for amb_render in self.amb_render_positions:
            center = self._grid_to_pixel(amb_render)
            pygame.gfxdraw.filled_circle(surf, center[0], center[1], max_radius, (255, 140, 0, 28))
            pygame.gfxdraw.aacircle(surf, center[0], center[1], max_radius, (255, 140, 0, 90))

            for i in range(self.coverage_ring_count):
                phase = ((self.coverage_pulse_t / self.coverage_pulse_period_sec) + i / self.coverage_ring_count) % 1.0
                radius = int(base_radius + phase * (max_radius - base_radius))
                alpha = int(220 * (1.0 - phase))
                if radius <= 0 or alpha <= 0:
                    continue
                pygame.gfxdraw.aacircle(surf, center[0], center[1], radius, (255, 140, 0, alpha))
                if radius > 1:
                    pygame.gfxdraw.aacircle(surf, center[0], center[1], radius - 1, (255, 140, 0, alpha))
        self.screen.blit(surf, (0, 0))

    def _draw_flood_animations(self) -> None:
        if not self.flood_animations:
            return
        now = pygame.time.get_ticks()
        surf = self.overlay_surface
        surf.fill((0, 0, 0, 0))
        max_radius = max(8, int(self.cell_size * 1.8))
        for anim in self.flood_animations:
            edge = self.simulation.graph.edges.get(anim["edge_key"])
            if edge is None:
                continue
            ra = self._cell_rect(edge.u).center
            rb = self._cell_rect(edge.v).center
            mid = ((ra[0] + rb[0]) // 2, (ra[1] + rb[1]) // 2)

            elapsed = now - anim["started_at"]
            progress = max(0.0, min(1.0, elapsed / self.flood_animation_duration_ms))
            radius = int(max(2, self.cell_size * 0.25) + progress * max_radius)
            alpha = int(220 * (1.0 - progress))
            if alpha <= 0 or radius <= 0:
                continue
            pygame.gfxdraw.aacircle(surf, mid[0], mid[1], radius, (60, 130, 255, alpha))
            if radius > 1:
                pygame.gfxdraw.aacircle(surf, mid[0], mid[1], radius - 1, (60, 130, 255, alpha))
            if radius > 2:
                pygame.gfxdraw.aacircle(surf, mid[0], mid[1], radius - 2, (60, 130, 255, max(0, alpha - 60)))

            spike_alpha = int(255 * (1.0 - progress))
            pygame.draw.line(self.screen, (60, 130, 255), ra, rb, 2)

            spike_color = (240, 90, 90, spike_alpha)
            pygame.gfxdraw.aacircle(surf, mid[0], mid[1], max(3, self.cell_size // 6), spike_color)
        self.screen.blit(surf, (0, 0))

    def _draw_ambulances(self) -> None:
        px = max(10, min(self.cell_size - 4, 52))
        for amb_render in self.amb_render_positions:
            center = self._grid_to_pixel(amb_render)
            spr = self.sprites.get("ambulance", px)
            self._blit_sprite_centered(spr, center)

    def _draw_team(self) -> None:
        if self.team_render_pos is None:
            return
        px = max(10, min(self.cell_size - 2, 54))
        center = self._grid_to_pixel(self.team_render_pos)
        spr = self.sprites.get("team", px)
        self._blit_sprite_centered(spr, center)

    def _dijkstra_path_ui(self, src: Position, dst: Position) -> List[Position]:
        if src == dst:
            return [src]
        graph = self.simulation.graph
        dist: Dict[Position, float] = {src: 0.0}
        parent: Dict[Position, Optional[Position]] = {src: None}
        pq: List[Tuple[float, Position]] = [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, float("inf")):
                continue
            if u == dst:
                break
            for v in graph.get_all_neighbors(u, passable_only=True):
                edge = graph.get_edge(u, v)
                if edge is None or not edge.passable:
                    continue
                nd = d + edge.effective_cost
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    parent[v] = u
                    heapq.heappush(pq, (nd, v))
        if dst not in parent:
            return []
        path: List[Position] = []
        cur: Optional[Position] = dst
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        return path

    def _blocked_signature(self) -> FrozenSet:
        return frozenset(k for k, e in self.simulation.graph.edges.items() if not e.passable)

    def _compute_team_route(self) -> None:
        sim = self.simulation
        if sim.team_position is None or sim.civilian_index >= len(sim.civilians_in_order):
            self.team_path = []
            self.team_path_signature = ()
            return
        target = sim.civilians_in_order[sim.civilian_index]
        sig = (sim.team_position, target, self._blocked_signature())
        if sig == self.team_path_signature and self.team_path:
            return
        self.team_path_signature = sig
        self.team_path = self._dijkstra_path_ui(sim.team_position, target)

    def _dash_period(self) -> float:
        return float(max(8, self.cell_size // 2)) + float(max(6, self.cell_size // 3))

    def _draw_dashed_polyline(
        self,
        surf: pygame.Surface,
        points: List[Tuple[int, int]],
        color: Tuple[int, int, int, int],
        width: int,
        dash_len: float,
        gap_len: float,
        phase: float,
    ) -> None:
        if len(points) < 2:
            return
        seg_lens: List[float] = []
        total = 0.0
        for i in range(len(points) - 1):
            x1, y1 = points[i]
            x2, y2 = points[i + 1]
            d = math.hypot(x2 - x1, y2 - y1)
            seg_lens.append(d)
            total += d
        if total <= 0:
            return
        period = dash_len + gap_len
        s = -(phase % period)
        while s < total:
            a = max(0.0, s)
            b = min(total, s + dash_len)
            if a < b:
                self._draw_subsegment(surf, points, seg_lens, a, b, color, width)
            s += period

    def _draw_subsegment(
        self,
        surf: pygame.Surface,
        points: List[Tuple[int, int]],
        seg_lens: List[float],
        a: float,
        b: float,
        color: Tuple[int, int, int, int],
        width: int,
    ) -> None:
        cum = 0.0
        for i, slen in enumerate(seg_lens):
            if slen <= 0 or cum + slen < a:
                cum += slen
                continue
            if cum > b:
                break
            x1, y1 = points[i]
            x2, y2 = points[i + 1]
            ts = max(0.0, (a - cum) / slen)
            te = min(1.0, (b - cum) / slen)
            if te > ts:
                sx = int(x1 + ts * (x2 - x1))
                sy = int(y1 + ts * (y2 - y1))
                ex = int(x1 + te * (x2 - x1))
                ey = int(y1 + te * (y2 - y1))
                pygame.draw.line(surf, color, (sx, sy), (ex, ey), width)
            cum += slen

    def _draw_team_path(self) -> None:
        if not self.show_team_path:
            return
        if not self.team_path or len(self.team_path) < 2:
            return

        points: List[Tuple[int, int]] = []
        if self.team_render_pos is not None:
            points.append(self._grid_to_pixel(self.team_render_pos))
        else:
            points.append(self._grid_to_pixel(self.team_path[0]))
        for p in self.team_path[1:]:
            points.append(self._grid_to_pixel(p))

        surf = self.overlay_surface
        surf.fill((0, 0, 0, 0))

        for i in range(len(points) - 1):
            pygame.draw.line(surf, (74, 120, 255, 55), points[i], points[i + 1], max(6, self.cell_size // 5))

        dash_len = float(max(8, self.cell_size // 2))
        gap_len = float(max(6, self.cell_size // 3))
        self._draw_dashed_polyline(
            surf,
            points,
            (74, 120, 255, 230),
            max(2, self.cell_size // 10),
            dash_len,
            gap_len,
            self.team_path_phase,
        )

        target_pos = self.team_path[-1]
        target_center = self._grid_to_pixel((float(target_pos[0]), float(target_pos[1])))
        pulse = (math.sin(self.selection_pulse_t * 2 * math.pi / 1.4) + 1.0) / 2.0
        ring_radius = max(8, int(self.cell_size * 0.55)) + int(pulse * 5)
        ring_alpha = int(140 + 70 * pulse)
        pygame.gfxdraw.aacircle(surf, target_center[0], target_center[1], ring_radius, (74, 120, 255, ring_alpha))
        if ring_radius > 1:
            pygame.gfxdraw.aacircle(surf, target_center[0], target_center[1], ring_radius - 1, (74, 120, 255, ring_alpha))

        self.screen.blit(surf, (0, 0))
        self._draw_reach_animations()

    def _draw_reach_animations(self) -> None:
        if not self.reach_animations:
            return
        now = pygame.time.get_ticks()
        surf = self.overlay_surface
        surf.fill((0, 0, 0, 0))
        for anim in self.reach_animations:
            center = self._grid_to_pixel(anim["pos"])
            elapsed = now - anim["started_at"]
            progress = max(0.0, min(1.0, elapsed / self.reach_animation_duration_ms))
            
            # Multi-ring pulse
            for i in range(3):
                ring_progress = (progress + i * 0.2) % 1.0
                radius = int(self.cell_size * 0.5 + ring_progress * self.cell_size * 2.5)
                alpha = int(200 * (1.0 - ring_progress))
                if alpha > 0 and radius > 0:
                    pygame.gfxdraw.aacircle(surf, center[0], center[1], radius, (52, 199, 126, alpha))
                    pygame.gfxdraw.aacircle(surf, center[0], center[1], radius + 1, (52, 199, 126, alpha // 2))
        self.screen.blit(surf, (0, 0))

    def _draw_civilians(self) -> None:
        px = max(10, min(self.cell_size - 8, 48))
        badge = max(11, min(self.cell_size // 4 + 4, 18))
        for idx, civ in enumerate(self.simulation.civilians_in_order):
            rect = self._cell_rect(civ)
            spr = self.sprites.get("civilian", px)
            self._blit_sprite_centered(spr, rect.center)
            reached = idx < self.simulation.civilian_index
            badge_color = THEME["accent_success"] if reached else (220, 70, 130)
            bx = rect.right - badge - 3
            by = rect.bottom - badge - 3
            badge_rect = pygame.Rect(bx, by, badge, badge)
            _draw_rounded_rect(self.screen, badge_color, badge_rect, radius=badge // 2)
            label = self.font_small.render(str(idx + 1), True, (255, 255, 255))
            self.screen.blit(label, label.get_rect(center=badge_rect.center))

    def _draw_grid_legend(self) -> None:
        view_label = "3D Iso" if self.view_mode == "iso" else "Top"
        text = f"City Grid {self.rows}x{self.cols}  |  Step {self.current_step}/{self.max_steps}  |  Zoom {int(self.zoom_level * 100)}%  |  View: {view_label}"
        title = self._text(text, self.font_bold, THEME["text_primary"])
        self.screen.blit(title, (GRID_PAD, GRID_PAD - 6))

        legend_y = GRID_AREA_H - 26
        legend_x = GRID_PAD
        legend_h = 22
        legend_w = GRID_AREA_W - 2 * GRID_PAD

        legend_rect = pygame.Rect(legend_x, legend_y, legend_w, legend_h)
        _draw_rounded_rect(
            self.screen,
            (252, 253, 255),
            legend_rect,
            radius=6,
            border=1,
            border_color=THEME["panel_border"],
        )

        cx = legend_rect.x + 8
        cy = legend_rect.y + legend_rect.h // 2

        items: List[str] = [
            "Hospital",
            "School",
            "Industrial",
            "Residential",
            "Power Plant",
            "Ambulance Depot",
            "Empty",
        ]
        for label in items:
            sk = location_type_to_sprite_key(label)
            spr = self.sprites.get(sk, LEGEND_ICON_PX)
            sy = cy - spr.get_height() // 2
            self.screen.blit(spr, (cx, sy))
            text_surf = self._text(label, self.font_small, THEME["text_muted"])
            self.screen.blit(text_surf, (cx + spr.get_width() + 6, cy - 7))
            cx += spr.get_width() + 6 + text_surf.get_width() + 12

        team_swatch_x = cx
        team_spr = self.sprites.get("team", LEGEND_ICON_PX)
        self.screen.blit(team_spr, (team_swatch_x, cy - team_spr.get_height() // 2))
        team_label = self._text("Team", self.font_small, THEME["text_muted"])
        self.screen.blit(team_label, (team_swatch_x + team_spr.get_width() + 6, cy - 7))
        cx = team_swatch_x + team_spr.get_width() + 6 + team_label.get_width() + 12

        amb_swatch_x = cx
        amb_spr = self.sprites.get("ambulance", LEGEND_ICON_PX)
        self.screen.blit(amb_spr, (amb_swatch_x, cy - amb_spr.get_height() // 2))
        amb_label = self._text("Ambulance", self.font_small, THEME["text_muted"])
        self.screen.blit(amb_label, (amb_swatch_x + amb_spr.get_width() + 6, cy - 7))
        cx = amb_swatch_x + amb_spr.get_width() + 6 + amb_label.get_width() + 12

        civ_swatch_x = cx
        civ_spr = self.sprites.get("civilian", LEGEND_ICON_PX)
        self.screen.blit(civ_spr, (civ_swatch_x, cy - civ_spr.get_height() // 2))
        civ_label = self._text("Civilian", self.font_small, THEME["text_muted"])
        self.screen.blit(civ_label, (civ_swatch_x + civ_spr.get_width() + 6, cy - 7))

    def _layout_status(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for n in self.simulation.graph.nodes.values():
            counts[n.location_type] = counts.get(n.location_type, 0) + 1
        return counts

    def _network_status(self) -> Dict[str, int]:
        passable = sum(1 for e in self.simulation.graph.edges.values() if e.passable)
        blocked = sum(1 for e in self.simulation.graph.edges.values() if not e.passable)
        residential = sum(1 for e in self.simulation.graph.edges.values() if e.passable and e.base_cost == 0.8)
        return {"passable": passable, "blocked": blocked, "residential_roads": residential}

    def _ambulance_status(self) -> Dict[str, object]:
        return {
            "count": len(self.simulation.ambulance_positions),
            "positions": list(self.simulation.ambulance_positions),
        }

    def _risk_status(self) -> Dict[str, int]:
        counts = {"Low": 0, "Medium": 0, "High": 0}
        for n in self.simulation.graph.nodes.values():
            counts[n.risk_level] = counts.get(n.risk_level, 0) + 1
        return counts

    def _draw_panel_section(self, x: int, y: int, title: str, lines: List[str]) -> int:
        title_surf = self._text(title, self.font_bold, THEME["text_primary"])
        self.screen.blit(title_surf, (x, y))
        y += 22
        for line in lines:
            surf = self._text(line, self.font_small, THEME["text_muted"])
            self.screen.blit(surf, (x, y))
            y += 16
        return y + 6

    def _draw_horizontal_bar(self, x: int, y: int, w: int, h: int, ratio: float, color: Tuple[int, int, int]) -> None:
        ratio = max(0.0, min(1.0, ratio))
        track = pygame.Rect(x, y, w, h)
        _draw_rounded_rect(self.screen, (228, 232, 242), track, radius=h // 2)
        if ratio > 0:
            fill = pygame.Rect(x, y, max(2, int(w * ratio)), h)
            _draw_rounded_rect(self.screen, color, fill, radius=h // 2)

    def _draw_stacked_bar(self, x: int, y: int, w: int, h: int, segments: List[Tuple[float, Tuple[int, int, int]]]) -> None:
        track = pygame.Rect(x, y, w, h)
        _draw_rounded_rect(self.screen, (228, 232, 242), track, radius=h // 2)
        total = sum(seg[0] for seg in segments)
        if total <= 0:
            return
        cx = x
        for value, color in segments:
            seg_w = int(w * (value / total))
            if seg_w <= 0:
                continue
            seg_rect = pygame.Rect(cx, y, seg_w, h)
            _draw_rounded_rect(self.screen, color, seg_rect, radius=h // 2)
            cx += seg_w

    def _draw_panels(self) -> None:
        panel_rect = pygame.Rect(PANEL_X, 0, PANEL_W, WINDOW_H)
        pygame.draw.rect(self.screen, THEME["panel_bg"], panel_rect)
        pygame.draw.line(self.screen, THEME["panel_border"], (PANEL_X, 0), (PANEL_X, WINDOW_H), 1)

        x = PANEL_X + 16
        y = 14

        title = self.font_bold.render("CityMind Status", True, THEME["text_primary"])
        self.screen.blit(title, (x, y))
        y += 28

        layout = self._layout_status()
        net = self._network_status()
        amb = self._ambulance_status()
        risk = self._risk_status()

        title_surf = self._text("Layout Status", self.font_bold, THEME["text_primary"])
        self.screen.blit(title_surf, (x, y))
        y += 22
        bar_w = PANEL_W - 80
        layout_pieces: List[Tuple[str, str]] = [
            ("Hospital", "H"),
            ("School", "S"),
            ("Industrial", "I"),
            ("Power Plant", "P"),
            ("Residential", "R"),
            ("Ambulance Depot", "AD"),
        ]
        cx = x
        cy = y
        for full, short in layout_pieces:
            count = layout.get(full, 0)
            if count <= 0:
                continue
            sk = location_type_to_sprite_key(full)
            icon = self.sprites.get(sk, PANEL_ICON_PX)
            chip_text = self._text(f"{short} {count}", self.font_small, THEME["text_primary"])
            chip_w = icon.get_width() + 4 + chip_text.get_width()
            if cx + chip_w > x + bar_w + 20:
                cx = x
                cy += icon.get_height() + 4
            self.screen.blit(icon, (cx, cy))
            self.screen.blit(chip_text, (cx + icon.get_width() + 4, cy + (icon.get_height() - chip_text.get_height()) // 2))
            cx += chip_w + 10
        y = cy + max(PANEL_ICON_PX, 16) + 8

        title_surf = self._text("Network Status", self.font_bold, THEME["text_primary"])
        self.screen.blit(title_surf, (x, y))
        y += 22
        total_roads = max(1, net["passable"] + net["blocked"])
        legend_text = self._text(f"Passable {net['passable']}  /  Blocked {net['blocked']}", self.font_small, THEME["text_muted"])
        self.screen.blit(legend_text, (x, y))
        y += 16
        self._draw_stacked_bar(
            x, y, bar_w, 8,
            [
                (net["passable"], THEME["accent_success"]),
                (net["blocked"], THEME["accent_danger"]),
            ],
        )
        y += 14
        residential_ratio = net["residential_roads"] / total_roads
        self._draw_horizontal_bar(x, y, bar_w, 6, residential_ratio, (120, 200, 130))
        residential_label = self._text(f"Residential roads: {net['residential_roads']}", self.font_small, THEME["text_muted"])
        self.screen.blit(residential_label, (x, y + 8))
        y += 28

        title_surf = self._text("Ambulance Status", self.font_bold, THEME["text_primary"])
        self.screen.blit(title_surf, (x, y))
        y += 22
        count_surf = self._text(f"Count: {amb['count']}", self.font_small, THEME["text_muted"])
        self.screen.blit(count_surf, (x, y))
        y += 16
        positions_text = self._text(f"Positions: {amb['positions']}", self.font_small, THEME["text_muted"])
        self.screen.blit(positions_text, (x, y))
        y += 16
        team_text = self._text(f"Team: {self.simulation.team_position}", self.font_small, THEME["text_muted"])
        self.screen.blit(team_text, (x, y))
        y += 18
        total_civs = max(1, len(self.simulation.civilians_in_order))
        progress_label = self._text(
            f"Civilians reached: {self.simulation.civilian_index}/{len(self.simulation.civilians_in_order)}",
            self.font_small,
            THEME["text_muted"],
        )
        self.screen.blit(progress_label, (x, y))
        y += 16
        self._draw_horizontal_bar(x, y, bar_w, 8, self.simulation.civilian_index / total_civs, THEME["accent_primary"])
        y += 18

        title_surf = self._text("Crime Risk Summary", self.font_bold, THEME["text_primary"])
        self.screen.blit(title_surf, (x, y))
        y += 22
        risk_total = max(1, risk["Low"] + risk["Medium"] + risk["High"])
        risk_rows = [
            ("Low", risk["Low"], RISK_COLOR["Low"]),
            ("Medium", risk["Medium"], RISK_COLOR["Medium"]),
            ("High", risk["High"], RISK_COLOR["High"]),
        ]
        for label, value, color in risk_rows:
            row_label = self._text(f"{label}: {value}", self.font_small, THEME["text_muted"])
            self.screen.blit(row_label, (x, y))
            self._draw_horizontal_bar(x + 110, y + 3, bar_w - 110, 8, value / risk_total, color)
            y += 16
        y += 6

        self._draw_event_log(x, y)

        self._draw_speed_slider()
        self._draw_buttons()

    def _draw_event_log(self, x: int, y: int) -> None:
        title_surf = self._text("Event Log", self.font_bold, THEME["text_primary"])
        self.screen.blit(title_surf, (x, y))
        y += 22

        printable = {
            "challenge1_complete",
            "challenge2_complete",
            "challenge3_complete",
            "challenge5_complete",
            "mission_initialized",
            "flood_event",
            "civilian_reached",
            "civilian_unreachable",
            "no_path_to_civilian",
            "simulation_complete",
        }

        log_w = PANEL_W - 32
        buttons_top = self.buttons[0]["rect"].y if self.buttons else WINDOW_H - 80
        log_h = max(80, min(220, buttons_top - y - 12))
        panel_rect = pygame.Rect(x, y, log_w, log_h)
        self.log_panel_rect = panel_rect
        _draw_rounded_rect(
            self.screen,
            (250, 251, 254),
            panel_rect,
            radius=6,
            border=1,
            border_color=THEME["panel_border"],
        )

        inner = panel_rect.inflate(-12, -12)
        self.log_inner_rect = inner

        indexed_events = [
            (i, e) for i, e in enumerate(self.simulation.event_log)
            if e.get("event_type") in printable
        ]
        now_ms = pygame.time.get_ticks()
        for idx, _e in indexed_events:
            if idx not in self.event_first_seen:
                self.event_first_seen[idx] = now_ms

        line_h = self.log_line_height
        total_h = max(0, len(indexed_events) * line_h)
        max_scroll = max(0, total_h - inner.h)
        if self.log_scroll_offset > max_scroll:
            self.log_scroll_offset = max_scroll
        if self.log_scroll_offset < 0:
            self.log_scroll_offset = 0

        prev_clip = self.screen.get_clip()
        self.screen.set_clip(inner)

        cursor_y = inner.y - self.log_scroll_offset
        for idx, e in indexed_events:
            if cursor_y + line_h < inner.y:
                cursor_y += line_h
                continue
            if cursor_y > inner.y + inner.h:
                break
            elapsed = now_ms - self.event_first_seen.get(idx, now_ms)
            alpha = 255 if elapsed >= self.log_fade_duration_ms else int(255 * (elapsed / self.log_fade_duration_ms))
            text = f"[{e.get('step')}] {e.get('event_type')}"
            base = self._text(text, self.font_small, THEME["text_muted"]).copy()
            if alpha < 255:
                base.set_alpha(alpha)
            self.screen.blit(base, (inner.x, cursor_y))
            cursor_y += line_h

        self.screen.set_clip(prev_clip)

        if total_h > inner.h:
            track = pygame.Rect(inner.right - 4, inner.y, 4, inner.h)
            pygame.draw.rect(self.screen, (220, 224, 234), track, border_radius=2)
            ratio_h = inner.h / total_h
            handle_h = max(20, int(inner.h * ratio_h))
            scroll_ratio = self.log_scroll_offset / max(1, max_scroll)
            handle_y = int(inner.y + scroll_ratio * (inner.h - handle_h))
            handle = pygame.Rect(inner.right - 4, handle_y, 4, handle_h)
            pygame.draw.rect(self.screen, THEME["accent_primary"], handle, border_radius=2)

    def _is_button_disabled(self, action: str) -> bool:
        if self.is_initializing:
            return action != "quit"
        sim_done = (
            self.simulation_initialized
            and self.current_step >= self.max_steps
        )
        if action == "init":
            return self.simulation_initialized
        if action in {"step", "play"}:
            return sim_done
        if action == "reset":
            return False
        return False

    def _draw_buttons(self) -> None:
        for btn in self.buttons:
            disabled = self._is_button_disabled(btn["action"])
            btn["disabled"] = disabled

            highlight = False
            if btn["action"] == "toggle_roads" and self.show_roads:
                highlight = True
            elif btn["action"] == "toggle_cov" and self.show_ambulance_coverage:
                highlight = True
            elif btn["action"] == "toggle_risk" and self.show_risk_heatmap:
                highlight = True
            elif btn["action"] == "toggle_view" and self.view_mode == "iso":
                highlight = True
            elif btn["action"] == "play" and self.is_playing:
                highlight = True

            if disabled:
                bg = (236, 238, 244)
                text_color = (170, 175, 188)
                border_color = (215, 218, 228)
            elif self.button_pressed_action == btn["action"]:
                bg = THEME["accent_primary_active"]
                text_color = (255, 255, 255)
                border_color = THEME["btn_border"]
            elif highlight:
                bg = THEME["btn_bg_active"]
                text_color = (255, 255, 255)
                border_color = THEME["btn_border"]
            elif self.hovered_button == btn["action"]:
                bg = THEME["btn_bg_hover"]
                text_color = THEME["text_primary"]
                border_color = THEME["btn_border"]
            else:
                bg = THEME["btn_bg"]
                text_color = THEME["text_primary"]
                border_color = THEME["btn_border"]

            _draw_rounded_rect(self.screen, bg, btn["rect"], radius=8, border=1, border_color=border_color)
            label = self._text(btn["label"], self.font, text_color)
            self.screen.blit(label, label.get_rect(center=btn["rect"].center))

        self._draw_button_ripples()

    def _draw_button_ripples(self) -> None:
        if not self.button_ripples:
            return
        now = pygame.time.get_ticks()
        surviving: List[Dict] = []
        for r in self.button_ripples:
            elapsed = now - r["started_at"]
            if elapsed > self.ripple_duration_ms:
                continue
            progress = elapsed / self.ripple_duration_ms
            rect: pygame.Rect = r["rect"]
            origin = r["pos"]
            max_radius = int(max(rect.w, rect.h) * 0.9)
            radius = int(max_radius * progress)
            alpha = int(180 * (1.0 - progress))
            if radius <= 0 or alpha <= 0:
                continue
            ripple_surf = pygame.Surface((rect.w * 2, rect.h * 2), pygame.SRCALPHA)
            cx = origin[0] - rect.x + rect.w // 2
            cy = origin[1] - rect.y + rect.h // 2
            pygame.gfxdraw.filled_circle(ripple_surf, cx, cy, radius, (255, 255, 255, alpha // 2))
            pygame.gfxdraw.aacircle(ripple_surf, cx, cy, radius, (255, 255, 255, alpha))
            prev_clip = self.screen.get_clip()
            self.screen.set_clip(rect)
            self.screen.blit(ripple_surf, (rect.x - rect.w // 2, rect.y - rect.h // 2))
            self.screen.set_clip(prev_clip)
            surviving.append(r)
        self.button_ripples = surviving

    def _ms_to_slider_x(self, ms: int) -> int:
        ratio = (ms - self.slider_min_ms) / max(1, self.slider_max_ms - self.slider_min_ms)
        ratio = max(0.0, min(1.0, ratio))
        return int(self.slider_rect.x + ratio * self.slider_rect.w)

    def _snap_slider_to_nearest_tick(self) -> None:
        nearest = min(
            self.slider_ticks_ms,
            key=lambda t: abs(t - self.play_interval_ms),
        )
        if abs(nearest - self.play_interval_ms) <= self.slider_snap_threshold_ms:
            self.play_interval_ms = nearest
            self._update_slider_handle()

    def _draw_speed_slider(self) -> None:
        x = PANEL_X + 16
        sy = self.slider_rect.y - 22
        title = self.font_small.render("Play speed", True, THEME["text_muted"])
        self.screen.blit(title, (x, sy))
        value_surf = self.font_small.render(f"{self.play_interval_ms} ms/step", True, THEME["text_primary"])
        self.screen.blit(value_surf, (x + self.slider_rect.w - value_surf.get_width(), sy))

        _draw_rounded_rect(self.screen, (228, 232, 242), self.slider_rect, radius=4)
        ratio = (self.play_interval_ms - self.slider_min_ms) / max(1, self.slider_max_ms - self.slider_min_ms)
        filled = pygame.Rect(self.slider_rect.x, self.slider_rect.y, int(self.slider_rect.w * ratio), self.slider_rect.h)
        _draw_rounded_rect(self.screen, THEME["accent_primary"], filled, radius=4)

        tick_y_top = self.slider_rect.bottom + 2
        tick_y_bot = tick_y_top + 5
        for ms in self.slider_ticks_ms:
            tx = self._ms_to_slider_x(ms)
            color = THEME["accent_primary"] if abs(ms - self.play_interval_ms) <= self.slider_snap_threshold_ms else (180, 188, 206)
            pygame.draw.line(self.screen, color, (tx, tick_y_top), (tx, tick_y_bot), 1)
            label_surf = self.font_small.render(str(ms), True, THEME["text_muted"])
            label_x = tx - label_surf.get_width() // 2
            label_x = max(self.slider_rect.x - 4, min(label_x, self.slider_rect.right - label_surf.get_width() + 4))
            self.screen.blit(label_surf, (label_x, tick_y_bot + 2))

        handle_color = THEME["accent_primary_active"] if self.slider_dragging else (60, 80, 130)
        _draw_rounded_rect(self.screen, handle_color, self.slider_handle_rect, radius=4)
        if self.slider_dragging:
            self._draw_slider_value_bubble()

    def _draw_slider_value_bubble(self) -> None:
        bubble_text = f"{self.play_interval_ms} ms"
        text_surf = self.font_small.render(bubble_text, True, (255, 255, 255))
        pad_x = 8
        pad_y = 4
        bubble_w = text_surf.get_width() + pad_x * 2
        bubble_h = text_surf.get_height() + pad_y * 2
        bubble_x = self.slider_handle_rect.centerx - bubble_w // 2
        bubble_y = self.slider_handle_rect.top - bubble_h - 6
        bubble_x = max(PANEL_X + 4, min(bubble_x, PANEL_X + PANEL_W - bubble_w - 4))
        bubble_rect = pygame.Rect(bubble_x, bubble_y, bubble_w, bubble_h)
        bubble_surf = pygame.Surface((bubble_w, bubble_h + 6), pygame.SRCALPHA)
        _draw_rounded_rect(bubble_surf, (29, 35, 51), pygame.Rect(0, 0, bubble_w, bubble_h), radius=6)
        tip = [
            (bubble_w // 2 - 5, bubble_h),
            (bubble_w // 2 + 5, bubble_h),
            (bubble_w // 2, bubble_h + 5),
        ]
        pygame.draw.polygon(bubble_surf, (29, 35, 51), tip)
        bubble_surf.blit(text_surf, (pad_x, pad_y))
        self.screen.blit(bubble_surf, bubble_rect.topleft)

    def _draw_hover_tooltip(self) -> None:
        if self.hover_cell is None or self.hover_cell_started_at is None:
            return
        elapsed = pygame.time.get_ticks() - self.hover_cell_started_at
        if elapsed < self.tooltip_delay_ms:
            return
        fade_t = elapsed - self.tooltip_delay_ms
        alpha = 255 if fade_t >= self.tooltip_fade_in_ms else int(255 * (fade_t / self.tooltip_fade_in_ms))

        node = self.simulation.graph.nodes[self.hover_cell]
        lines = [
            f"Cell {self.hover_cell}",
            f"Type: {node.location_type}",
            f"Density: {node.population_density:.1f}",
            f"Risk: {node.risk_level} (x{node.risk_multiplier:.2f})",
            f"Cluster: {node.cluster_id}",
            f"Accessible: {node.accessible}",
        ]
        max_w = max(self.font_small.size(line)[0] for line in lines) + 14
        height = len(lines) * 14 + 12
        mx, my = pygame.mouse.get_pos()
        tx = min(mx + 14, GRID_AREA_W - max_w - 4)
        ty = min(my + 14, WINDOW_H - height - 4)
        rect = pygame.Rect(tx, ty, max_w, height)

        tooltip_surf = pygame.Surface((max_w, height), pygame.SRCALPHA)
        _draw_rounded_rect(tooltip_surf, (255, 255, 240), tooltip_surf.get_rect(), radius=6, border=1, border_color=(120, 120, 140))
        oy = 6
        for line in lines:
            surf = self.font_small.render(line, True, THEME["text_primary"])
            tooltip_surf.blit(surf, (7, oy))
            oy += 14
        if alpha < 255:
            tooltip_surf.set_alpha(alpha)
        self.screen.blit(tooltip_surf, (tx, ty))

    def _draw_inspector(self) -> None:
        if self.inspector_anim_t <= 0.001 or self.selected_cell is None:
            self.inspector_close_btn_rect = pygame.Rect(0, 0, 0, 0)
            return

        node = self.simulation.graph.nodes[self.selected_cell]

        full_w = 360
        card_w = max(20, int(full_w * self.inspector_anim_t))
        card_h = 180
        legend_top = GRID_AREA_H - 26
        card_y = legend_top - card_h - 8
        card_x = GRID_PAD
        slide_in = int((1.0 - self.inspector_anim_t) * 18)
        card_y += slide_in

        card_rect = pygame.Rect(card_x, card_y, card_w, card_h)
        card_surf = pygame.Surface((card_rect.w, card_rect.h), pygame.SRCALPHA)

        _draw_rounded_rect(
            card_surf,
            (255, 255, 255),
            card_surf.get_rect(),
            radius=10,
            border=1,
            border_color=THEME["panel_border"],
        )
        accent_strip = pygame.Rect(0, 0, 4, card_surf.get_height())
        _draw_rounded_rect(card_surf, THEME["accent_primary"], accent_strip, radius=2)

        title = self._text("Cell Inspector", self.font_bold, THEME["text_primary"])
        card_surf.blit(title, (12, 10))

        close_w = 22
        close_rect_local = pygame.Rect(card_w - close_w - 8, 8, close_w, close_w)
        _draw_rounded_rect(card_surf, (244, 246, 252), close_rect_local, radius=6)
        x_color = (90, 100, 130)
        rcx, rcy = close_rect_local.center
        offset = 5
        pygame.draw.line(card_surf, x_color, (rcx - offset, rcy - offset), (rcx + offset, rcy + offset), 2)
        pygame.draw.line(card_surf, x_color, (rcx - offset, rcy + offset), (rcx + offset, rcy - offset), 2)

        ly = 36
        head = self._text(f"Cell {self.selected_cell}", self.font_small, THEME["text_muted"])
        card_surf.blit(head, (12, ly))
        ly += 18

        isk = location_type_to_sprite_key(node.location_type)
        ic = self.sprites.get(isk, INSPECTOR_ICON_PX)
        card_surf.blit(ic, (12, ly))
        type_txt = self._text(f"Type: {node.location_type}", self.font_small, THEME["text_muted"])
        card_surf.blit(type_txt, (12 + ic.get_width() + 8, ly + (ic.get_height() - type_txt.get_height()) // 2))
        ly += max(ic.get_height(), 18)

        rest = [
            f"Density: {node.population_density:.2f}",
            f"Risk: {node.risk_level} (x{node.risk_multiplier:.2f})",
            f"Cluster: {node.cluster_id}",
            f"Incident rate: {node.incident_rate:.2f}",
            f"Accessible: {node.accessible}",
        ]
        for line in rest:
            surf = self._text(line, self.font_small, THEME["text_muted"])
            card_surf.blit(surf, (12, ly))
            ly += 16

        if self.inspector_anim_t < 1.0:
            card_surf.set_alpha(int(255 * self.inspector_anim_t))

        self.screen.blit(card_surf, card_rect.topleft)
        self.inspector_close_btn_rect = pygame.Rect(
            card_rect.x + close_rect_local.x,
            card_rect.y + close_rect_local.y,
            close_rect_local.w,
            close_rect_local.h,
        )

    def handle_button(self, action: str) -> None:
        if action == "init":
            self.initialize_simulation()
        elif action == "play":
            if not self.simulation_initialized:
                self.initialize_simulation()
            self.is_playing = not self.is_playing
        elif action == "step":
            self.step_once()
        elif action == "reset":
            self.reset_simulation()
        elif action == "toggle_roads":
            self.show_roads = not self.show_roads
        elif action == "toggle_cov":
            self.show_ambulance_coverage = not self.show_ambulance_coverage
        elif action == "toggle_risk":
            self.show_risk_heatmap = not self.show_risk_heatmap
        elif action == "toggle_view":
            self.view_mode = "iso" if self.view_mode == "top" else "top"
            self.pan_offset_x = 0.0
            self.pan_offset_y = 0.0
        elif action == "recenter":
            self.pan_offset_x = 0.0
            self.pan_offset_y = 0.0
            self.zoom_target = 1.0
        elif action == "zoom_in":
            self.zoom_target = min(2.5, round(self.zoom_target + 0.1, 4))
        elif action == "zoom_out":
            self.zoom_target = max(0.5, round(self.zoom_target - 0.1, 4))
        elif action == "quit":
            pygame.event.post(pygame.event.Event(pygame.QUIT))

    def handle_events(self) -> bool:
        mouse_pos = pygame.mouse.get_pos()
        self.hovered_button = None
        for btn in self.buttons:
            if btn["rect"].collidepoint(mouse_pos):
                self.hovered_button = btn["action"]
                break

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

            if event.type == pygame.MOUSEMOTION:
                mx, my = event.pos
                if self.is_panning and self.pan_start_mouse is not None and self.pan_start_offset is not None:
                    dx = mx - self.pan_start_mouse[0]
                    dy = my - self.pan_start_mouse[1]
                    self.pan_offset_x = self.pan_start_offset[0] + dx
                    self.pan_offset_y = self.pan_start_offset[1] + dy
                    self._clamp_pan()
                else:
                    new_hover = self._hit_cell(mx, my) if mx < GRID_AREA_W else None
                    if new_hover != self.hover_cell:
                        self.hover_cell = new_hover
                        self.hover_cell_started_at = pygame.time.get_ticks() if new_hover is not None else None
                if self.slider_dragging:
                    self._set_speed_from_mouse(mx)

            if event.type == pygame.MOUSEBUTTONDOWN and event.button in (2, 3):
                mx, my = event.pos
                if mx < GRID_AREA_W:
                    self.is_panning = True
                    self.pan_start_mouse = (mx, my)
                    self.pan_start_offset = (self.pan_offset_x, self.pan_offset_y)
                    continue

            if event.type == pygame.MOUSEBUTTONUP and event.button in (2, 3):
                if self.is_panning:
                    self.is_panning = False
                    self.pan_start_mouse = None
                    self.pan_start_offset = None
                continue

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                pos = event.pos
                handled = False
                if (
                    self.help_badge_rect.w > 0
                    and self.help_badge_rect.collidepoint(pos)
                ):
                    self.show_help_overlay = not self.show_help_overlay
                    self.help_overlay_target_t = 1.0 if self.show_help_overlay else 0.0
                    handled = True
                if not handled and (
                    self.selected_cell is not None
                    and self.inspector_close_btn_rect.w > 0
                    and self.inspector_close_btn_rect.collidepoint(pos)
                ):
                    self.selected_cell = None
                    handled = True
                if handled:
                    continue
                for btn in self.buttons:
                    if btn["rect"].collidepoint(pos):
                        if btn.get("disabled", False):
                            handled = True
                            break
                        self.button_pressed_action = btn["action"]
                        self.button_ripples.append(
                            {
                                "action": btn["action"],
                                "rect": btn["rect"].copy(),
                                "pos": pos,
                                "started_at": pygame.time.get_ticks(),
                            }
                        )
                        self.handle_button(btn["action"])
                        handled = True
                        break
                if not handled and self.slider_handle_rect.collidepoint(pos):
                    self.slider_dragging = True
                    handled = True
                if not handled and self.slider_rect.collidepoint(pos):
                    self._set_speed_from_mouse(pos[0])
                    self.slider_dragging = True
                    handled = True
                if not handled:
                    cell = self._hit_cell(*pos)
                    if cell is not None:
                        self.selected_cell = cell

            if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                if self.slider_dragging:
                    self._snap_slider_to_nearest_tick()
                self.slider_dragging = False
                self.button_pressed_action = None

            if event.type == pygame.MOUSEWHEEL:
                mx, my = pygame.mouse.get_pos()
                if self.log_panel_rect is not None and self.log_panel_rect.collidepoint(mx, my):
                    step_pixels = self.log_line_height * 2
                    self.log_scroll_offset -= event.y * step_pixels
                elif mx < GRID_AREA_W:
                    if event.y > 0:
                        self._zoom_toward_cursor(+0.1, mx, my)
                    elif event.y < 0:
                        self._zoom_toward_cursor(-0.1, mx, my)

            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_QUESTION, pygame.K_SLASH, pygame.K_F1):
                    self.show_help_overlay = not self.show_help_overlay
                    self.help_overlay_target_t = 1.0 if self.show_help_overlay else 0.0
                elif event.key == pygame.K_SPACE:
                    self.handle_button("play")
                elif event.key == pygame.K_RIGHT:
                    self.handle_button("step")
                elif event.key == pygame.K_r:
                    self.handle_button("toggle_roads")
                elif event.key == pygame.K_c:
                    self.handle_button("toggle_cov")
                elif event.key == pygame.K_h:
                    self.handle_button("toggle_risk")
                elif event.key == pygame.K_p:
                    self.show_team_path = not self.show_team_path
                elif event.key == pygame.K_v:
                    self.handle_button("toggle_view")
                elif event.key == pygame.K_HOME:
                    self.handle_button("recenter")
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS):
                    self.handle_button("zoom_in")
                elif event.key == pygame.K_MINUS:
                    self.handle_button("zoom_out")
                elif event.key == pygame.K_ESCAPE:
                    if self.show_help_overlay:
                        self.show_help_overlay = False
                        self.help_overlay_target_t = 0.0
                    elif self.selected_cell is not None:
                        self.selected_cell = None
                    else:
                        return False
        return True

    def _draw_loading_overlay(self) -> None:
        if not self.is_initializing and self.init_error is None:
            return

        card_w, card_h = 600, 80
        cx = (WINDOW_W - card_w) // 2
        cy = 20
        card = pygame.Rect(cx, cy, card_w, card_h)
        
        # Draw sleek shadow and card
        shadow = pygame.Surface((card_w + 10, card_h + 10), pygame.SRCALPHA)
        _draw_rounded_rect(shadow, (0, 0, 0, 40), shadow.get_rect(), radius=14)
        self.screen.blit(shadow, (cx - 2, cy + 2))
        _draw_rounded_rect(self.screen, (255, 255, 255), card, radius=14, border=1, border_color=THEME["panel_border"])

        if self.init_error:
            err_surf = self.font.render(self.init_error, True, THEME["accent_danger"])
            self.screen.blit(err_surf, (cx + 24, cy + 18))
            hint = self.font_small.render("Press Reset and try again.", True, THEME["text_muted"])
            self.screen.blit(hint, (cx + 24, cy + 42))
            return

        title = self.font_bold.render("City Initialization Phase", True, THEME["text_primary"])
        self.screen.blit(title, (cx + 24, cy + 14))

        elapsed = max(0.0, time.time() - self.init_started_at)
        elapsed_text = self.font_small.render(f"Elapsed: {elapsed:4.1f} s", True, THEME["text_muted"])
        self.screen.blit(elapsed_text, (cx + card_w - elapsed_text.get_width() - 24, cy + 16))

        # Draw steps
        steps = [
            (1, "Layout"),
            (2, "Roads"),
            (3, "Risk ML"),
            (4, "Ambulances"),
            (5, "Mission")
        ]
        
        sx = cx + 24
        sy = cy + 46
        for step_num, label in steps:
            color = THEME["accent_primary"] if self.init_step >= step_num else THEME["text_muted"]
            circle_color = THEME["accent_primary"] if self.init_step > step_num else (THEME["accent_primary"] if self.init_step == step_num else (200, 200, 200))
            
            # Draw circle
            pygame.gfxdraw.aacircle(self.screen, sx + 8, sy + 6, 8, circle_color)
            pygame.gfxdraw.filled_circle(self.screen, sx + 8, sy + 6, 8, circle_color)
            
            # Inner white dot for current step
            if self.init_step == step_num:
                pulse = (math.sin(elapsed * 6) + 1.0) / 2.0
                prad = 2 + int(2 * pulse)
                pygame.gfxdraw.aacircle(self.screen, sx + 8, sy + 6, prad, (255, 255, 255))
                pygame.gfxdraw.filled_circle(self.screen, sx + 8, sy + 6, prad, (255, 255, 255))
            elif self.init_step > step_num:
                # checkmark ish
                pygame.draw.line(self.screen, (255, 255, 255), (sx + 5, sy + 6), (sx + 7, sy + 9), 2)
                pygame.draw.line(self.screen, (255, 255, 255), (sx + 7, sy + 9), (sx + 12, sy + 3), 2)

            text_surf = self.font_small.render(label, True, color)
            self.screen.blit(text_surf, (sx + 22, sy - 1))
            
            sx += 105

    def run(self) -> None:
        running = True
        while running:
            dt_ms = self.clock.tick(60)
            dt_seconds = dt_ms / 1000.0

            running = self.handle_events()

            if self._needs_animation_snap:
                self._snap_animation_to_state()
                self._needs_animation_snap = False

            if self.is_playing and self.simulation_initialized and self.current_step < self.max_steps and not self.is_initializing:
                now = pygame.time.get_ticks()
                if now - self.last_play_tick >= self.play_interval_ms:
                    self.last_play_tick = now
                    self.step_once()

            self._update_animations(dt_seconds)

            self.screen.fill(THEME["bg"])
            if self.view_mode == "iso":
                self._draw_iso_scene()
            else:
                self._draw_grid()
                self._draw_roads()
                self._draw_ambulance_coverage()
                self._draw_flood_animations()
                self._draw_ambulances()
                self._draw_team_path()
                self._draw_team()
                self._draw_civilians()
            self._draw_grid_legend()
            self._draw_help_badge()
            self._draw_panels()
            self._draw_inspector()
            self._draw_hover_tooltip()
            self._draw_toasts()
            self._draw_help_overlay()
            self._draw_loading_overlay()
            pygame.display.flip()

        pygame.quit()


def main() -> None:
    ui = CityMindUI(rows=20, cols=20, seed=11)
    ui.run()


if __name__ == "__main__":
    main()
