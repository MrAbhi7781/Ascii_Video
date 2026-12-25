#!/usr/bin/env python3
"""True ASCII Video Converter (brightness-mapped characters, B&W or Color)."""
import subprocess
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------- SETTINGS ----------
VIDEO = "her_eyes.mp4"            # your input video
OUTPUT = "her_eyes_true_ascii.mp4" # output file
COLS = 180                        # sharpness (150-220 works great)
COLOR_MODE = "bw"                 # "bw" (crisp white on black) or "color" (vivid colored ASCII)
REVEAL_SECONDS = 3.5              # center-out reveal time (0 = start full immediately)

# True ASCII character ramp ordered from DARK (empty) -> BRIGHT (dense)
# Tip: Only use unique characters from your sentence here if you want,
# or keep this full ramp for the sharpest, most realistic eye details.
CHARS = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
# ------------------------------

CW, CH = 12, 15  # pixel size of each character cell

def load_font(size=12):
    for name in ("consolab.ttf", "DejaVuSansMono-Bold.ttf", "Menlo.ttc", "cour.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()

def build_char_atlas(chars):
    """Render each character into a binary mask sorted from lightest to densest."""
    font = load_font(16)
    atlas = []
    for ch in chars:
        img = Image.new("L", (CW, CH), 0)
        ImageDraw.Draw(img).text((0, -1), ch, fill=255, font=font)
        atlas.append(np.array(img, dtype=np.float32) / 255.0)
    return np.stack(atlas)  # shape: (len(chars), CH, CW)

def build_radial_map(out_h, out_w):
    """Distance from center (0 -> 1) for smooth iris reveal."""
    y, x = np.ogrid[:out_h, :out_w]
    cy, cx = out_h / 2.0, out_w / 2.0
    dist = np.sqrt(((y - cy) / cy) ** 2 + ((x - cx) / cx) ** 2)
    return dist / dist.max()

def frame_to_true_ascii(frame, atlas, cols, rows, radial_map, progress):
    # Resize frame to the character grid
    small = cv2.resize(frame, (cols, rows), interpolation=cv2.INTER_AREA)

    # Convert to grayscale and boost contrast so eye details stand out sharply
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    # Slightly darken shadows so the background stays crisp black
    norm = (gray.astype(np.float32) / 255.0) ** 1.15

    # Map each pixel's brightness to a specific character shape
    num_chars = len(atlas)
    idx = np.clip((norm * num_chars).astype(int), 0, num_chars - 1)

    # Build the pure black-and-white character canvas
    mask = atlas[idx].transpose(0, 2, 1, 3).reshape(rows * CH, cols * CW, 1)

    if COLOR_MODE == "bw":
        # Pure crisp white characters on deep black background
        art = np.repeat(mask * 255.0, 3, axis=2)
    else:
        # Vivid colored characters on pure black background (no fake overlay tint)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * 1.5, 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] * 1.35 + 25, 0, 255)
        colour = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
        big_col = np.repeat(np.repeat(colour, CH, axis=0), CW, axis=1)
        art = big_col * mask

    # Optional center-out reveal
    if progress < 1.0:
        visible = (radial_map <= progress).astype(np.float32)[:, :, None]
        art = art * visible

    return np.clip(art, 0, 255).astype(np.uint8)

def main():
    cap = cv2.VideoCapture(VIDEO)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {VIDEO}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("No frames found")

    h, w = frame.shape[:2]
    cols = COLS
    rows = max(1, round(cols * h / w * CW / CH))
    out_w, out_h = cols * CW, rows * CH
    out_w += out_w % 2
    out_h += out_h % 2

    ff = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{out_w}x{out_h}", "-r", str(fps), "-i", "-",
        "-i", VIDEO, "-map", "0:v", "-map", "1:a?",
        "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", OUTPUT], stdin=subprocess.PIPE)

    atlas = build_char_atlas(CHARS)
    radial_map = build_radial_map(rows * CH, cols * CW)
    reveal_frames = max(1, int(fps * REVEAL_SECONDS)) if REVEAL_SECONDS > 0 else 0

    n = 0
    while ok:
        raw_p = 1.0 if reveal_frames == 0 else min(1.0, (n + 1) / reveal_frames)
        progress = 1.0 - (1.0 - raw_p) ** 2.0

        art = frame_to_true_ascii(frame, atlas, cols, rows, radial_map, progress)
        art = cv2.copyMakeBorder(
            art, 0, out_h - art.shape[0], 0, out_w - art.shape[1], cv2.BORDER_CONSTANT
        )
        ff.stdin.write(art.tobytes())
        n += 1
        ok, frame = cap.read()

    cap.release()
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg failed")
    print(f"Done: {n} frames -> {OUTPUT} ({out_w}x{out_h})")

if __name__ == "__main__":
    main()