#!/usr/bin/env python3
"""Selective print compensation. Production uses B; --preset all compares presets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


DEFAULT_PRESET = "print_extreme"  # 077 B · 极致鲜艳版

PRESETS = {
    "light": {
        "name_cn": "轻度补偿",
        "gamma": 1.04,
        "shadow_lift": 3.0,
        "saturation_multiplier": 1.10,
        "protect_white_from": 245,
        "protect_black_to": 45,
        "color_difference_min": 12,
    },
    "standard": {
        "name_cn": "标准补偿",
        "gamma": 1.08,
        "shadow_lift": 6.0,
        "saturation_multiplier": 1.16,
        "protect_white_from": 245,
        "protect_black_to": 45,
        "color_difference_min": 12,
    },
    "strong": {
        "name_cn": "加强补偿",
        "gamma": 1.13,
        "shadow_lift": 10.0,
        "saturation_multiplier": 1.24,
        "protect_white_from": 245,
        "protect_black_to": 45,
        "color_difference_min": 12,
    },
    "print_balanced": {
        "name_cn": "浓艳平衡版",
        "gamma": 1.10,
        "shadow_lift": 8.0,
        "saturation_multiplier": 1.34,
        "contrast": 1.04,
        "warm_saturation_multiplier": 1.15,
        "red_saturation_multiplier": 1.12,
        "dark_value_lift": 6.0,
        "protect_white_from": 245,
        "protect_black_to": 45,
        "color_difference_min": 12,
    },
    "print_bold": {
        "name_cn": "最艳丽大胆版",
        "gamma": 1.08,
        "shadow_lift": 6.0,
        "saturation_multiplier": 1.42,
        "contrast": 1.08,
        "warm_saturation_multiplier": 1.22,
        "red_saturation_multiplier": 1.18,
        "dark_value_lift": 8.0,
        "protect_white_from": 245,
        "protect_black_to": 45,
        "color_difference_min": 12,
    },
    "print_extreme": {
        "name_cn": "极致鲜艳版",
        "gamma": 1.04,
        "shadow_lift": 4.0,
        "saturation_multiplier": 1.55,
        "contrast": 1.12,
        "warm_saturation_multiplier": 1.30,
        "red_saturation_multiplier": 1.25,
        "dark_value_lift": 8.0,
        "protect_white_from": 245,
        "protect_black_to": 45,
        "color_difference_min": 12,
    },
}


def compensate(rgb: np.ndarray, params: dict) -> np.ndarray:
    rgbf = rgb.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)

    rgb_min = rgb.min(axis=2)
    rgb_max = rgb.max(axis=2)
    color_difference = rgb_max.astype(np.int16) - rgb_min.astype(np.int16)
    near_white = (rgb_min >= params["protect_white_from"]) & (rgb_max >= params["protect_white_from"])
    near_black = rgb_max <= params["protect_black_to"]
    # Only compensate visibly chromatic pixels. This keeps neutral gray/white
    # areas and black outlines from becoming tinted or washed out.
    colored = (color_difference >= params["color_difference_min"]) & ~near_white & ~near_black

    gamma = params["gamma"]
    lifted_v = np.power(v / 255.0, 1.0 / gamma) * 255.0
    shadow_lift = params["shadow_lift"] * (1.0 - v / 255.0)
    new_v = np.clip(lifted_v + shadow_lift, 0.0, 255.0)
    new_s = np.clip(s * params["saturation_multiplier"], 0.0, 255.0)

    if "contrast" in params:
        new_v = np.clip(128.0 + (new_v - 128.0) * params["contrast"], 0.0, 255.0)
    hue_orange_yellow = (h >= 8) & (h <= 35)
    hue_red = (h <= 8) | (h >= 170)
    warm_mask = colored & hue_orange_yellow
    red_mask = colored & hue_red
    new_s = np.where(
        warm_mask,
        np.clip(new_s * params.get("warm_saturation_multiplier", 1.0), 0.0, 255.0),
        new_s,
    )
    new_s = np.where(
        red_mask,
        np.clip(new_s * params.get("red_saturation_multiplier", 1.0), 0.0, 255.0),
        new_s,
    )
    dark_mask = colored & (v < 160)
    new_v = np.where(
        dark_mask,
        np.clip(new_v + params.get("dark_value_lift", 0.0), 0.0, 255.0),
        new_v,
    )

    v = np.where(colored, new_v, v)
    s = np.where(colored, new_s, s)
    adjusted = cv2.cvtColor(cv2.merge((h, s, v)).astype(np.uint8), cv2.COLOR_HSV2RGB)

    # Smoothly blend antialiased boundary pixels instead of creating a hard halo.
    strength = np.clip((color_difference.astype(np.float32) - 4.0) / 24.0, 0.0, 1.0)
    strength *= (~near_white & ~near_black).astype(np.float32)
    strength *= colored.astype(np.float32) + (~colored & (color_difference >= 4)).astype(np.float32) * 0.35
    out = rgbf * (1.0 - strength[..., None]) + adjusted.astype(np.float32) / 255.0 * strength[..., None]
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("--preset", choices=[*PRESETS, "all"], default=DEFAULT_PRESET)
    args = ap.parse_args()

    source = Image.open(args.source).convert("RGBA")
    source_array = np.asarray(source)
    rgb = source_array[..., :3]
    alpha = source_array[..., 3:4]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = {
        "source": str(args.source),
        "method": "selective HSV saturation + gamma/shadow lift; near-white and near-black protected",
        "presets": {},
    }
    for key in PRESETS if args.preset == "all" else [args.preset]:
        params = PRESETS[key]
        output = args.output_dir / f"{args.source.stem}_{key}.png"
        adjusted = np.concatenate((compensate(rgb, params), alpha), axis=2)
        Image.fromarray(adjusted).save(output, optimize=True)
        records["presets"][key] = {"output": str(output), **params}

    (args.output_dir / f"{args.source.stem}_compensation_params.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(records, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
