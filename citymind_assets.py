"""
Procedural PNG sprites for CityMind GUI entities.
Loads from gui_assets/*.png when present; otherwise generates and saves once.
"""

from __future__ import annotations

import os
from typing import Callable, Dict, Tuple

import pygame

BASE_SIZE = 64

_ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gui_assets")

_LOCATION_KEYS = (
    "hospital",
    "school",
    "industrial",
    "residential",
    "power_plant",
    "ambulance_depot",
    "empty",
)

_AGENT_KEYS = ("team", "ambulance", "civilian")


def _ensure_asset_dir() -> None:
    os.makedirs(_ASSET_DIR, exist_ok=True)


def _save_surface(name: str, surf: pygame.Surface) -> None:
    _ensure_asset_dir()
    path_png = os.path.join(_ASSET_DIR, f"{name}.png")
    path_bmp = os.path.join(_ASSET_DIR, f"{name}.bmp")
    try:
        pygame.image.save(surf, path_png)
    except Exception:
        pygame.image.save(surf.convert(24), path_bmp)


def _load_or_build(name: str, builder: Callable[[], pygame.Surface]) -> pygame.Surface:
    path_png = os.path.join(_ASSET_DIR, f"{name}.png")
    path_bmp = os.path.join(_ASSET_DIR, f"{name}.bmp")
    if os.path.isfile(path_png):
        return pygame.image.load(path_png).convert_alpha()
    if os.path.isfile(path_bmp):
        return pygame.image.load(path_bmp).convert_alpha()
    surf = builder()
    _save_surface(name, surf)
    return surf.convert_alpha()


def _mk(size: int = BASE_SIZE) -> pygame.Surface:
    s = pygame.Surface((size, size), pygame.SRCALPHA)
    s.fill((0, 0, 0, 0))
    return s


def _draw_hospital() -> pygame.Surface:
    s = _mk()
    pygame.draw.rect(s, (245, 245, 250), (8, 18, 48, 38), border_radius=4)
    pygame.draw.rect(s, (200, 210, 225), (8, 18, 48, 38), width=2, border_radius=4)
    pygame.draw.rect(s, (255, 70, 70), (26, 28, 12, 18))
    pygame.draw.rect(s, (255, 255, 255), (29, 32, 6, 10))
    pygame.draw.rect(s, (255, 255, 255), (26, 34, 12, 4))
    pygame.draw.rect(s, (180, 195, 215), (14, 38, 8, 10))
    pygame.draw.rect(s, (180, 195, 215), (42, 38, 8, 10))
    return s


def _draw_school() -> pygame.Surface:
    s = _mk()
    pygame.draw.rect(s, (230, 235, 245), (10, 24, 44, 32), border_radius=3)
    pygame.draw.polygon(s, (210, 120, 85), [(32, 12), (52, 24), (12, 24)])
    pygame.draw.rect(s, (255, 220, 80), (28, 8, 8, 12))
    for i, x in enumerate((16, 28, 40)):
        pygame.draw.rect(s, (130, 170, 230), (x, 32, 10, 10), border_radius=2)
    pygame.draw.rect(s, (90, 110, 140), (27, 42, 10, 14))
    return s


def _draw_industrial() -> pygame.Surface:
    s = _mk()
    pygame.draw.rect(s, (120, 125, 135), (8, 28, 22, 28))
    pygame.draw.rect(s, (95, 100, 110), (30, 22, 26, 34))
    pygame.draw.rect(s, (85, 90, 98), (38, 12, 10, 14))
    pygame.draw.circle(s, (160, 165, 175), (43, 8), 5)
    pygame.draw.circle(s, (175, 180, 190), (46, 6), 3)
    pygame.draw.rect(s, (255, 190, 70), (14, 38, 8, 8))
    return s


def _draw_residential() -> pygame.Surface:
    s = _mk()
    pygame.draw.rect(s, (210, 235, 215), (6, 44, 52, 14))
    pygame.draw.rect(s, (190, 210, 195), (10, 30, 44, 18))
    pygame.draw.polygon(s, (165, 95, 70), [(32, 14), (54, 30), (10, 30)])
    pygame.draw.rect(s, (230, 200, 140), (22, 34, 12, 14))
    pygame.draw.circle(s, (180, 210, 255), (18, 38), 4)
    pygame.draw.circle(s, (180, 210, 255), (46, 38), 4)
    return s


def _draw_power_plant() -> pygame.Surface:
    s = _mk()
    pygame.draw.rect(s, (175, 180, 190), (12, 24, 40, 32))
    pygame.draw.rect(s, (155, 160, 170), (18, 14, 12, 18))
    pygame.draw.rect(s, (155, 160, 170), (34, 18, 10, 14))
    pts = [(16, 52), (24, 36), (32, 44), (40, 28), (48, 52)]
    pygame.draw.lines(s, (255, 210, 60), False, pts, 3)
    pygame.draw.circle(s, (255, 230, 90), (40, 26), 6)
    return s


def _draw_ambulance_depot() -> pygame.Surface:
    s = _mk()
    pygame.draw.rect(s, (55, 58, 68), (8, 20, 48, 38), border_radius=4)
    pygame.draw.rect(s, (75, 78, 88), (12, 38, 40, 16), border_radius=2)
    pygame.draw.rect(s, (90, 95, 105), (14, 26, 36, 12))
    pygame.draw.rect(s, (255, 90, 90), (28, 30, 8, 8))
    pygame.draw.rect(s, (255, 255, 255), (30, 32, 4, 4))
    pygame.draw.rect(s, (255, 255, 255), (28, 33, 8, 2))
    return s


def _draw_empty() -> pygame.Surface:
    s = _mk()
    pygame.draw.rect(s, (228, 233, 242), (4, 4, 56, 56), border_radius=6)
    for i in range(5):
        for j in range(5):
            cx, cy = 12 + i * 10, 12 + j * 10
            pygame.draw.circle(s, (210, 218, 230), (cx, cy), 2)
    return s


def _draw_team() -> pygame.Surface:
    s = _mk()
    pygame.draw.circle(s, (74, 120, 255), (32, 22), 12)
    pygame.draw.circle(s, (255, 255, 255), (32, 20), 7)
    pygame.draw.rect(s, (55, 95, 220), pygame.Rect(22, 34, 20, 26), border_radius=6)
    pygame.draw.rect(s, (255, 200, 80), pygame.Rect(26, 38, 12, 8), border_radius=2)
    pygame.draw.circle(s, (255, 255, 255), (36, 44), 3)
    return s


def _draw_ambulance() -> pygame.Surface:
    s = _mk()
    pygame.draw.rect(s, (250, 252, 255), (6, 28, 52, 22), border_radius=5)
    pygame.draw.rect(s, (35, 40, 55), (44, 32, 10, 14), border_radius=3)
    pygame.draw.rect(s, (255, 60, 60), (8, 34, 38, 6))
    pygame.draw.circle(s, (40, 45, 55), (18, 52), 5)
    pygame.draw.circle(s, (40, 45, 55), (46, 52), 5)
    pygame.draw.rect(s, (255, 90, 90), pygame.Rect(28, 30, 10, 10))
    pygame.draw.rect(s, (255, 255, 255), pygame.Rect(31, 33, 4, 4))
    pygame.draw.rect(s, (255, 255, 255), pygame.Rect(28, 34, 10, 2))
    pygame.draw.polygon(s, (255, 230, 80), [(52, 34), (58, 38), (52, 42)])
    return s


def _draw_civilian() -> pygame.Surface:
    s = _mk()
    pygame.draw.circle(s, (255, 200, 185), (32, 18), 11)
    pygame.draw.arc(s, (230, 140, 125), pygame.Rect(18, 8, 28, 28), 3.5, 6.0, 2)
    pygame.draw.rect(s, (220, 70, 130), pygame.Rect(22, 30, 20, 26), border_radius=8)
    pygame.draw.rect(s, (180, 55, 105), pygame.Rect(24, 44, 8, 14), border_radius=3)
    pygame.draw.rect(s, (180, 55, 105), pygame.Rect(34, 44, 8, 14), border_radius=3)
    return s


_BUILDERS: Dict[str, Callable[[], pygame.Surface]] = {
    "hospital": _draw_hospital,
    "school": _draw_school,
    "industrial": _draw_industrial,
    "residential": _draw_residential,
    "power_plant": _draw_power_plant,
    "ambulance_depot": _draw_ambulance_depot,
    "empty": _draw_empty,
    "team": _draw_team,
    "ambulance": _draw_ambulance,
    "civilian": _draw_civilian,
}


def location_type_to_sprite_key(location_type: str) -> str:
    return {
        "Hospital": "hospital",
        "School": "school",
        "Industrial": "industrial",
        "Residential": "residential",
        "Power Plant": "power_plant",
        "Ambulance Depot": "ambulance_depot",
        "Empty": "empty",
    }.get(location_type, "empty")


class SpriteSheet:
    """Master sprites at BASE_SIZE; scaled copies are cached."""

    def __init__(self) -> None:
        self._masters: Dict[str, pygame.Surface] = {}
        self._scaled_cache: Dict[Tuple[str, int], pygame.Surface] = {}
        for name, builder in _BUILDERS.items():
            self._masters[name] = _load_or_build(name, builder)

    def get(self, name: str, pixel_size: int, smooth: bool = True) -> pygame.Surface:
        pixel_size = max(8, int(pixel_size))
        key = (name, pixel_size)
        hit = self._scaled_cache.get(key)
        if hit is not None:
            return hit
        master = self._masters.get(name)
        if master is None:
            master = self._masters["empty"]
        if pixel_size == BASE_SIZE:
            scaled = master.copy()
        elif smooth:
            scaled = pygame.transform.smoothscale(master, (pixel_size, pixel_size))
        else:
            scaled = pygame.transform.scale(master, (pixel_size, pixel_size))
        if len(self._scaled_cache) > 400:
            self._scaled_cache.clear()
        self._scaled_cache[key] = scaled
        return scaled


def preload_defaults(sheet: SpriteSheet) -> None:
    """Warm common sizes so first frames stay smooth."""
    for px in (14, 16, 20, 24, 28, 32, 40, 48, 56):
        for name in _LOCATION_KEYS + _AGENT_KEYS:
            sheet.get(name, px)
