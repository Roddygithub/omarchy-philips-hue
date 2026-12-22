"""Screen color sampling and Hue Entertainment rendering for Screen Sync."""
from __future__ import annotations

import math
import shutil
import subprocess
import time

import hue_client as hue
from hue_entertainment import entertainment_credentials
from hue_music import ColorSmoother, choose_area, starting_colors
from hue_stream import Dtls, encode_frame
from hue_transport import DeadlineExceeded, operation_deadline

CAPTURE_SCALE = 0.05
CAPTURE_TIMEOUT = 2.0
FRAME_INTERVAL = 0.1
COLOR_SLEW = 4.0
DEFAULT_BRIGHTNESS = 0.7
MAX_CAPTURE_BYTES = 2 * 1024 * 1024
MAX_IMAGE_SIDE = 4096
MAX_POSITIONED_LIGHTS = 64

# Normalized map rectangle occupied by the screen (shared with ScreenMap.qml).
SCREEN_X0 = 0.22
SCREEN_X1 = 0.78
SCREEN_Y0 = 0.18
SCREEN_Y1 = 0.62
ZONE_HALF = 0.12
AMBIENT_BLEND = 0.5
AMBIENT_MAX = 0.6


def _tokens(data, count):
    """Read PPM header tokens, skipping comments and arbitrary whitespace."""
    offset = 0
    tokens = []
    while len(tokens) < count:
        while offset < len(data) and data[offset] in b" \t\r\n":
            offset += 1
        if offset < len(data) and data[offset] == ord("#"):
            while offset < len(data) and data[offset] not in b"\r\n":
                offset += 1
            continue
        start = offset
        while offset < len(data) and data[offset] not in b" \t\r\n#":
            offset += 1
        if start == offset:
            raise hue.HueError("Screen capture returned an invalid image")
        tokens.append(bytes(data[start:offset]))
    return tokens, offset


def parse_ppm(data):
    """Parse a binary P6 PPM image with 8-bit channels."""
    if not isinstance(data, (bytes, bytearray)) or len(data) > MAX_CAPTURE_BYTES:
        raise hue.HueError("Screen capture exceeded the size limit")
    tokens, offset = _tokens(data, 4)
    if tokens[0] != b"P6":
        raise hue.HueError("Screen capture returned an unsupported image format")
    try:
        width, height, maximum = (int(token) for token in tokens[1:])
    except ValueError:
        raise hue.HueError("Screen capture returned an invalid image header") from None
    if not (1 <= width <= MAX_IMAGE_SIDE and 1 <= height <= MAX_IMAGE_SIDE and
            width * height <= MAX_CAPTURE_BYTES // 3 and maximum == 255):
        raise hue.HueError("Screen capture returned an invalid image size")
    if offset >= len(data) or data[offset] not in b" \t\r\n":
        raise hue.HueError("Screen capture returned an invalid image header")
    offset += 1
    if data[offset - 1] == ord("\r") and offset < len(data) and data[offset] == ord("\n"):
        offset += 1
    pixels = data[offset:]
    if len(pixels) != width * height * 3:
        raise hue.HueError("Screen capture returned an incomplete image")
    return width, height, pixels


def default_positions(light_ids):
    """Place unconfigured lights left-to-right across the screen center."""
    ids = list(light_ids)
    count = len(ids)
    middle = (SCREEN_Y0 + SCREEN_Y1) / 2
    if count == 1:
        return {ids[0]: (0.5, middle)}
    return {light_id: (SCREEN_X0 + index / (count - 1) * (SCREEN_X1 - SCREEN_X0), middle)
            for index, light_id in enumerate(ids)}


def _saved_position(value):
    if not isinstance(value, dict) or set(value) != {"x", "y"}:
        return None
    x, y = value["x"], value["y"]
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) or
           not math.isfinite(item) or not 0.0 <= item <= 1.0 for item in (x, y)):
        return None
    return float(x), float(y)


def _box_average(pixels, width, height, start_x, end_x, start_y, end_y):
    red = green = blue = 0
    for y in range(start_y, end_y):
        row = y * width * 3
        for offset in range(row + start_x * 3, row + end_x * 3, 3):
            red += pixels[offset]
            green += pixels[offset + 1]
            blue += pixels[offset + 2]
    total = (end_x - start_x) * (end_y - start_y) * 255
    return red / total, green / total, blue / total


def _entertainment_to_screen_rect(x, y, z, width, height, band=0.25, depth_influence=0.5):
    """
    Map Entertainment API 3D position to screen sampling rectangle.
    
    Hue Entertainment coordinates (from bridge v2):
    - x: -1 (left) .. +1 (right) → horizontal screen position
    - y: -1 (rear) .. +1 (front/tv) → depth, controls zone width & ambient blend
    - z: -1 (floor) .. +1 (ceiling) → vertical screen position
    
    Returns (x0, y0, x1, y1) in pixel coordinates.
    """
    # Horizontal: map x to screen center, band = fraction of screen width
    # Depth influence: rear lights (y < 0) get wider zones, blend more to ambient
    d = max(0.0, (1.0 - y) / 2.0)  # 0 at front (y=1), 1 at rear (y=-1)
    # Smoothstep for natural falloff: d*d*(3-2*d)
    depth_factor = d * d * (3.0 - 2.0 * d)
    effective_band = band * (1.0 + 0.5 * depth_influence * depth_factor)
    
    centre_x = (x + 1.0) / 2.0
    half = effective_band / 2.0
    x0 = int(round(max(0.0, centre_x - half) * width))
    x1 = int(round(min(1.0, centre_x + half) * width))
    if x1 <= x0:
        x0 = min(x0, width - 1)
        x1 = x0 + 1
    
    # Vertical: z maps to top/bottom bands or full height
    rows = max(1, int(round(band * height)))
    if z > 1.0 / 3.0:
        y0, y1 = 0, rows                    # top of screen (ceiling lamps)
    elif z < -1.0 / 3.0:
        y0, y1 = height - rows, height      # bottom of screen (floor lamps)
    else:
        y0, y1 = 0, height                  # mid height → full vertical
    
    return x0, y0, x1, y1


def _zone_average(pixels, width, height, x, y):
    """Average a square zone around normalized (x,y) — fallback for 2D map positions."""
    x = max(0.0, min(1.0, x))
    y = max(0.0, min(1.0, y))
    start_x = max(0, min(width - 1, math.floor((x - ZONE_HALF) * width)))
    end_x = max(start_x + 1, min(width, math.ceil((x + ZONE_HALF) * width)))
    start_y = max(0, min(height - 1, math.floor((y - ZONE_HALF) * height)))
    end_y = max(start_y + 1, min(height, math.ceil((y + ZONE_HALF) * height)))
    return _box_average(pixels, width, height, start_x, end_x, start_y, end_y)


def spatial_colors_3d(width, height, pixels, positions_3d):
    """
    Sample each light's screen region from Entertainment API 3D positions.
    positions_3d: list of (x, y, z) in bridge coordinates [-1,1]³
    """
    if not isinstance(positions_3d, (list, tuple)) or not 1 <= len(positions_3d) <= MAX_POSITIONED_LIGHTS:
        raise hue.HueError("Screen Sync requires between 1 and 64 positioned color lights")
    
    whole = _box_average(pixels, width, height, 0, width, 0, height)
    colors = []
    for pos in positions_3d:
        if not isinstance(pos, (list, tuple)) or len(pos) != 3:
            raise hue.HueError("Invalid Screen Sync 3D light position")
        x, y, z = pos
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or
               not math.isfinite(v) or not -1.0 <= v <= 1.0 for v in (x, y, z)):
            raise hue.HueError("Invalid Screen Sync 3D light position")
        
        x0, y0, x1, y1 = _entertainment_to_screen_rect(x, y, z, width, height)
        local = _box_average(pixels, width, height, x0, x1, y0, y1)
        
        # Rear lights (y < 0) blend toward whole-screen average
        d = max(0.0, (1.0 - y) / 2.0)
        depth_factor = d * d * (3.0 - 2.0 * d)
        blend = min(AMBIENT_MAX, depth_factor * AMBIENT_BLEND * 1.5)
        
        colors.append(tuple(local[c] * (1 - blend) + whole[c] * blend for c in range(3)))
    return colors


def spatial_colors_2d(width, height, pixels, positions_2d):
    """
    Sample each light's screen region from 2D map positions (ScreenMap.qml).
    positions_2d: list of (x, y) in [0,1]² normalized map coords.
    Falls back to 2D zone sampling with ambient blend for distant lights.
    """
    if not isinstance(positions_2d, (list, tuple)) or not 1 <= len(positions_2d) <= MAX_POSITIONED_LIGHTS:
        raise hue.HueError("Screen Sync requires between 1 and 64 positioned color lights")
    
    whole = _box_average(pixels, width, height, 0, width, 0, height)
    colors = []
    for pos in positions_2d:
        if isinstance(pos, dict):
            pos = _saved_position(pos)
        if not isinstance(pos, (list, tuple)) or len(pos) != 2:
            raise hue.HueError("Invalid Screen Sync light position")
        x, y = pos
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or
               not math.isfinite(v) or not 0.0 <= v <= 1.0 for v in (x, y)):
            raise hue.HueError("Invalid Screen Sync light position")
        
        # Map from full map coords to screen rect coords
        screen_x = (x - SCREEN_X0) / (SCREEN_X1 - SCREEN_X0)
        screen_y = (y - SCREEN_Y0) / (SCREEN_Y1 - SCREEN_Y0)
        local = _zone_average(pixels, width, height, screen_x, screen_y)
        
        # Distance from screen rectangle → ambient blend
        outside = math.hypot(max(0.0, -screen_x, screen_x - 1.0),
                             max(0.0, -screen_y, screen_y - 1.0))
        blend = min(AMBIENT_MAX, outside * AMBIENT_BLEND)
        colors.append(tuple(local[c] * (1 - blend) + whole[c] * blend for c in range(3)))
    return colors


def sample_colors(data, positions):
    """Auto-detect 2D vs 3D positions and sample accordingly."""
    width, height, pixels = parse_ppm(data)
    if not positions:
        raise hue.HueError("No light positions provided")
    first = positions[0]
    if isinstance(first, dict):
        first = _saved_position(first)
    if isinstance(first, (list, tuple)) and len(first) == 3:
        return spatial_colors_3d(width, height, pixels, positions)
    return spatial_colors_2d(width, height, pixels, positions)


INTENSITY_PRESETS = {
    # (saturation_boost, gamma, smoothing_sec, max_brightness_cap)
    "subtle":   (1.15, 1.0, 0.30, 0.55),
    "moderate": (1.35, 1.0, 0.20, 0.70),
    "intense":  (1.65, 0.95, 0.10, 0.85),
    "ultra":    (2.00, 0.90, 0.05, 1.00),
}


class ScreenCapture:
    """Capture the whole desktop as a small PPM through grim (Wayland)."""

    def __init__(self, command=None):
        executable = shutil.which("grim")
        if not executable:
            raise hue.HueError("Screen Sync requires grim (Wayland screenshot tool)")
        self.command = command or [executable, "-s", str(CAPTURE_SCALE), "-t", "ppm", "-"]

    def read(self):
        try:
            result = subprocess.run(self.command, capture_output=True,
                                    timeout=CAPTURE_TIMEOUT, check=False)
        except subprocess.TimeoutExpired:
            raise hue.HueError("Screen capture timed out") from None
        except OSError:
            raise hue.HueError("Could not start screen capture with grim") from None
        if result.returncode != 0:
            raise hue.HueError("Screen capture failed")
        if len(result.stdout) > MAX_CAPTURE_BYTES:
            raise hue.HueError("Screen capture exceeded the size limit")
        return result.stdout


class ScreenSession:
    """Stream the colors of the screen to one room's Entertainment Area."""

    def __init__(self, room_id):
        credentials, key = entertainment_credentials(hue.read_json(hue.CREDS_FILE, {}))
        self.client = hue.HueClient(credentials, api_version="v2")
        self.connection = self.capture = None
        self.activated = False
        self.start_attempted = False
        self.sequence = 0
        self.room_id = room_id
        self.settings = {}
        self.brightness = DEFAULT_BRIGHTNESS
        self.zone_ids = []
        self.positions_3d = {}      # bridge 3D positions {light_id: (x,y,z)}
        self.positions_2d = {}      # 2D map positions {light_id: (x,y)}
        self.last_settings = 0.0
        resources = self.client._v2_data()
        state = self.client._normalize_v2(resources)
        self.area, self.channels, self.lights = choose_area(resources, state, room_id)
        self.original_colors = starting_colors(self.channels, self.lights)
        self.smoother = ColorSmoother(self.original_colors, rate_limit=COLOR_SLEW)
        self.started = None
        self.group = dict(state["groups"][room_id], id=room_id)
        if any(item.get("type") == "entertainment_configuration" and item.get("status") == "active"
               for item in resources):
            raise hue.HueError("Another Hue Entertainment stream is active; stop it first")
        try:
            self.reload_settings()
            self.capture = ScreenCapture()
            self.start_attempted = True
            self.client._request("PUT", self.path, {"action": "start"})
            self.activated = True
            self.connection = Dtls(self.client.bridge_ip, credentials["username"], key)
            self.started = time.monotonic()
            self.last_settings = self.started
        except BaseException:
            self.close()
            raise

    @property
    def path(self):
        return "/entertainment_configuration/" + self.area["id"]

    def reload_settings(self, resources=None):
        from hue_party import ordered_ids
        self.settings = hue.read_theme_config()
        options = self.settings.get("screenOptions", {}).get(self.room_id, {})
        brightness = options.get("brightness", DEFAULT_BRIGHTNESS) if isinstance(options, dict) else DEFAULT_BRIGHTNESS
        if isinstance(brightness, bool) or not isinstance(brightness, (int, float)) or not math.isfinite(brightness):
            brightness = DEFAULT_BRIGHTNESS
        self.brightness = max(0.1, min(1.0, float(brightness)))
        self.settings_stamp = self.config_stamp()
        
        # Ordered light IDs (party order + orphans)
        self.zone_ids = [key for key in ordered_ids(self.group, self.settings) if key in self.lights]
        self.zone_ids += [key for key in self.lights if key not in self.zone_ids]
        
        # Load 3D positions from Entertainment Area (bridge v2)
        self.positions_3d = self._load_bridge_positions(resources)
        
        # Load 2D map positions from user config (ScreenMap.qml)
        positions_2d = options.get("positions", {}) if isinstance(options, dict) else {}
        if not isinstance(positions_2d, dict):
            positions_2d = {}
        self.positions_2d = {}
        for light_id in self.zone_ids:
            pos = _saved_position(positions_2d.get(light_id))
            if pos:
                self.positions_2d[light_id] = pos
        
        # Apply intensity preset if set
        intensity = options.get("intensity", "moderate")
        preset = INTENSITY_PRESETS.get(intensity, INTENSITY_PRESETS["moderate"])
        self.saturation, self.gamma, self.smoothing, self.max_brightness = preset

    def _load_bridge_positions(self, resources=None):
        """Extract light 3D positions from bridge Entertainment Area channels."""
        positions = {}
        if resources is None:
            resources = self.client._v2_data()
        for item in resources:
            if item.get("type") != "entertainment_configuration":
                continue
            if item.get("id") != self.area["id"]:
                continue
            for ch in item.get("channels", []):
                ch_id = ch.get("channel_id")
                members = ch.get("members", [])
                if not members:
                    continue
                svc = members[0].get("service", {})
                light_rid = svc.get("rid")
                if not light_rid:
                    continue
                # light_rid format: "light/<id>"
                light_id = light_rid.split("/")[-1] if "/" in light_rid else light_rid
                pos = ch.get("position", {})
                x = pos.get("x", 0.0)
                y = pos.get("y", 0.0)
                z = pos.get("z", 0.0)
                if all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y, z)):
                    positions[light_id] = (float(x), float(y), float(z))
        return positions

    @staticmethod
    def config_stamp():
        try:
            return hue.CONFIG_FILE.stat().st_mtime_ns
        except OSError:
            return None

    def screen_colors(self, data):
        """Sample screen for each channel, averaging member lights."""
        # Use 3D only if ALL zone lights have valid bridge 3D positions
        use_3d = bool(self.positions_3d) and all(
            lid in self.positions_3d and
            isinstance(self.positions_3d[lid], (list, tuple)) and
            len(self.positions_3d[lid]) == 3 and
            all(isinstance(v, (int, float)) and math.isfinite(v) for v in self.positions_3d[lid])
            for lid in self.zone_ids
        )
        positions = []
        for light_id in self.zone_ids:
            if use_3d:
                positions.append(self.positions_3d[light_id])
            elif light_id in self.positions_2d:
                positions.append(self.positions_2d[light_id])
            else:
                # Default: center of screen
                positions.append((0.5, 0.4))
        
        if use_3d:
            sampled = spatial_colors_3d(*parse_ppm(data), positions)
        else:
            sampled = spatial_colors_2d(*parse_ppm(data), positions)
        
        by_light = dict(zip(self.zone_ids, sampled))
        targets = []
        for channel_id, light_ids in self.channels:
            colors = []
            for light_id in light_ids:
                light = self.lights.get(light_id)
                if not light:
                    continue
                state = light.get("state", {})
                if not state.get("on", True) or not state.get("reachable", True):
                    continue
                colors.append(by_light[light_id])
            red = sum(c[0] for c in colors) / len(colors) if colors else 0.0
            green = sum(c[1] for c in colors) / len(colors) if colors else 0.0
            blue = sum(c[2] for c in colors) / len(colors) if colors else 0.0
            targets.append((channel_id, red * self.brightness,
                            green * self.brightness, blue * self.brightness))
        return targets

    def frame(self):
        now = time.monotonic()
        if now - self.last_settings >= 1 or self.config_stamp() != self.settings_stamp:
            self.reload_settings()
            self.last_settings = now
        data = self.capture.read()
        # Apply intensity preset color processing
        raw_colors = self.screen_colors(data)
        processed = []
        for ch, r, g, b in raw_colors:
            # Saturation boost
            if self.saturation != 1.0:
                maxc = max(r, g, b)
                if maxc > 0:
                    r = min(1.0, r * self.saturation / max(1e-6, maxc))
                    g = min(1.0, g * self.saturation / max(1e-6, maxc))
                    b = min(1.0, b * self.saturation / max(1e-6, maxc))
            # Gamma
            if self.gamma != 1.0:
                r, g, b = r ** self.gamma, g ** self.gamma, b ** self.gamma
            processed.append((ch, r, g, b))
        colors = self.smoother.render(processed, now)
        entry = max(0, min(1, (now - self.started) / 0.4))
        entry = entry * entry * (3 - 2 * entry)
        original = {ch: (r, g, b) for ch, r, g, b in self.original_colors}
        colors = [(ch, *(old + (new - old) * entry for old, new in
                              zip(original[ch], (r, g, b))))
                  for ch, r, g, b in colors]
        self.connection.send(encode_frame(self.area["id"], self.sequence, colors))
        self.sequence = (self.sequence + 1) % 256

    def close(self):
        try:
            if self.connection:
                self.connection.close()
        finally:
            self.connection = None
            try:
                if self.activated or self.start_attempted:
                    try:
                        with operation_deadline(5):
                            self.client._request("PUT", self.path, {"action": "stop"})
                    except (hue.HueError, OSError, DeadlineExceeded):
                        pass
                    finally:
                        self.activated = False
                        self.start_attempted = False
            finally:
                self.capture = None
