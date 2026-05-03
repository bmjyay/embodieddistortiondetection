from __future__ import annotations
import json
import os
import textwrap
import time
from pathlib import Path
import pygame
STATE_PATH = Path(__file__).with_name(".display_state.json")
def _load_state() -> dict:
    try:
        return json.loads(STATE_PATH.read_text())
    except Exception:
        return {
            "distortion_type": "ready",
            "confidence": 1.0,
            "explanation": "Listening...",
            "triggered": False,
        }
def _draw_face(surface: pygame.Surface, state: dict) -> None:
    width, height = surface.get_size()
    triggered = bool(state.get("triggered"))
    confidence = float(state.get("confidence") or 0)
    distortion_type = str(state.get("distortion_type") or "none")
    explanation = str(state.get("explanation") or "")
    bg = (16, 22, 30)
    accent = (237, 93, 80) if triggered else (80, 190, 120)
    face = (255, 174, 74) if triggered else (255, 216, 76)
    ink = (22, 24, 29)
    text = (242, 245, 247)
    muted = (166, 176, 188)
    surface.fill(bg)
    cx, cy = width // 2, int(height * 0.35)
    radius = min(width, height) // 5
    pygame.draw.circle(surface, accent, (cx, cy), radius + 12)
    pygame.draw.circle(surface, face, (cx, cy), radius)
    eye_radius = max(8, radius // 10)
    pygame.draw.circle(surface, ink, (cx - radius // 3, cy - radius // 4), eye_radius)
    pygame.draw.circle(surface, ink, (cx + radius // 3, cy - radius // 4), eye_radius)

    mouth_y = cy + radius // 3
    mouth_width = radius
    mouth_depth = max(18, radius // 4)
    points = []
    for i in range(33):
        t = -1.0 + (2.0 * i / 32)
        x = cx + int(t * mouth_width / 2)
        curve = (1.0 - t * t) * mouth_depth
        y = mouth_y - int(curve) if triggered else mouth_y + int(curve)
        points.append((x, y))
    pygame.draw.lines(surface, ink, False, points, max(6, radius // 15))

    title_font = pygame.font.Font(None, 56)
    meta_font = pygame.font.Font(None, 34)
    body_font = pygame.font.Font(None, 26)
    title = "Distortion detected" if triggered else "No distortion"
    title_image = title_font.render(title, True, text)
    surface.blit(title_image, title_image.get_rect(center=(width // 2, int(height * 0.62))))
    meta = f"{distortion_type}  |  {confidence:.0%}"
    meta_image = meta_font.render(meta, True, accent)
    surface.blit(meta_image, meta_image.get_rect(center=(width // 2, int(height * 0.72))))
    wrapped = textwrap.wrap(explanation, width=58)[:4]
    y = int(height * 0.80)
    for line in wrapped:
        image = body_font.render(line, True, muted)
        surface.blit(image, image.get_rect(center=(width // 2, y)))
        y += 28
def main() -> None:
    os.environ.setdefault("XDG_RUNTIME_DIR", "/run/user/1000")
    os.environ.setdefault("WAYLAND_DISPLAY", "wayland-0")
    os.environ.setdefault("SDL_VIDEODRIVER", "wayland")
    pygame.init()
    pygame.font.init()
    screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    pygame.display.set_caption("Embodied Distortion Detection")
    pygame.mouse.set_visible(False)
    last_mtime = None
    state = _load_state()
    clock = pygame.time.Clock()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q):
                return
        try:
            mtime = STATE_PATH.stat().st_mtime
        except FileNotFoundError:
            mtime = None
        if mtime != last_mtime:
            state = _load_state()
            last_mtime = mtime
        _draw_face(screen, state)
        pygame.display.flip()
        clock.tick(8)
        time.sleep(0.05)

if __name__ == "__main__":
    main()

