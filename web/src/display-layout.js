/**
 * Aspect-ratio-locked GPU/UEFI display sizing and Expand/Fullscreen UI state helpers.
 *
 * Keeps the `<canvas>` inner content box strictly proportional to the guest
 * framebuffer's intrinsic pixel dimensions so `virtio-input.js` absolute tablet
 * mapping against `canvas.getBoundingClientRect()` has zero letterbox offset at
 * every container size (Split, Expand, and Fullscreen).
 *
 * SPDX-License-Identifier: Apache-2.0
 */

export const DISPLAY_MODE = Object.freeze({
  NORMAL: "normal",
  EXPAND: "expand",
});

/**
 * Parse `?display=expand` from a URL query string.
 *
 * @param {string} search
 * @returns {"normal" | "expand"}
 */
export function parseDisplayModeParam(search) {
  const params = new URLSearchParams(search || "");
  const raw = String(params.get("display") || "")
    .trim()
    .toLowerCase();
  if (raw === "expand" || raw === "expanded") {
    return DISPLAY_MODE.EXPAND;
  }
  return DISPLAY_MODE.NORMAL;
}

/**
 * Compute fitted CSS content-box dimensions `(width, height)` for a framebuffer
 * inside `(containerWidth, containerHeight)` preserving exact aspect ratio with
 * zero internal letterboxing and zero overflow.
 *
 * @param {{
 *   containerWidth?: number,
 *   containerHeight?: number,
 *   contentWidth?: number,
 *   contentHeight?: number,
 *   allowUpscale?: boolean,
 *   maxScale?: number,
 * }} [opts]
 * @returns {{ width: number, height: number, scale: number }}
 */
export function computeFittedCanvasSize({
  containerWidth,
  containerHeight,
  contentWidth,
  contentHeight,
  allowUpscale = true,
  maxScale = Infinity,
} = {}) {
  const cw = Number(containerWidth);
  const ch = Number(containerHeight);
  const fw = Number(contentWidth);
  const fh = Number(contentHeight);
  if (
    !Number.isFinite(cw) ||
    !Number.isFinite(ch) ||
    !Number.isFinite(fw) ||
    !Number.isFinite(fh) ||
    cw <= 0 ||
    ch <= 0 ||
    fw <= 0 ||
    fh <= 0
  ) {
    return { width: 0, height: 0, scale: 0 };
  }

  const maxW = Math.floor(cw);
  const maxH = Math.floor(ch);
  if (maxW <= 0 || maxH <= 0) {
    return { width: 0, height: 0, scale: 0 };
  }

  const scaleX = maxW / fw;
  const scaleY = maxH / fh;
  let scale = Math.min(scaleX, scaleY);
  if (!allowUpscale) {
    scale = Math.min(1, scale);
  }
  if (Number.isFinite(maxScale) && maxScale > 0) {
    scale = Math.min(maxScale, scale);
  }
  if (scale <= 0) {
    return { width: 0, height: 0, scale: 0 };
  }

  if (scale < scaleX && scale < scaleY) {
    const width = Math.max(1, Math.min(maxW, Math.round(fw * scale)));
    const height = Math.max(1, Math.min(maxH, Math.round(fh * scale)));
    return { width, height, scale };
  }

  if (scaleX <= scaleY) {
    const width = maxW;
    const height = Math.max(1, Math.min(maxH, Math.round((width * fh) / fw)));
    return { width, height, scale: width / fw };
  }

  const height = maxH;
  const width = Math.max(1, Math.min(maxW, Math.round((height * fw) / fh)));
  return { width, height, scale: height / fh };
}

/**
 * Compute pure UI presentation state for the display header Expand/Fullscreen,
 * host cursor hiding, and Pointer Lock controls.
 *
 * @param {{
 *   visible?: boolean,
 *   expanded?: boolean,
 *   fullscreen?: boolean,
 *   fullscreenSupported?: boolean,
 *   virtioInput?: boolean,
 *   hasFrames?: boolean,
 *   pointerLocked?: boolean,
 *   pointerLockSupported?: boolean,
 * }} [state]
 */
export function computeGpuDisplayUiState({
  visible = false,
  expanded = false,
  fullscreen = false,
  fullscreenSupported = true,
  virtioInput = false,
  hasFrames = false,
  pointerLocked = false,
  pointerLockSupported = false,
} = {}) {
  const isVisible = Boolean(visible);
  const isVirtio = Boolean(virtioInput);
  const effectiveExpanded = isVisible && Boolean(expanded);
  const effectiveFullscreen = isVisible && Boolean(fullscreen);
  const hideHostCursor = isVisible && isVirtio && Boolean(hasFrames);
  const effectivePointerLocked = isVisible && isVirtio && Boolean(pointerLocked);
  return {
    effectiveExpanded,
    effectiveFullscreen,
    hideHostCursor,
    effectivePointerLocked,
    stageExpandedClass: effectiveExpanded,
    appExpandedClass: effectiveExpanded,
    expandButton: {
      label: effectiveExpanded ? "Split" : "Expand",
      active: effectiveExpanded,
      ariaPressed: effectiveExpanded,
      title: effectiveExpanded
        ? "Return to split console and display view"
        : "Expand display to full stage width",
      ariaLabel: effectiveExpanded ? "Split console and display view" : "Expand display",
    },
    fullscreenButton: {
      hidden: !fullscreenSupported,
      label: effectiveFullscreen ? "Exit Full" : "Fullscreen",
      active: effectiveFullscreen,
      ariaPressed: effectiveFullscreen,
      title: effectiveFullscreen ? "Exit fullscreen display (Esc)" : "Enter fullscreen display",
      ariaLabel: effectiveFullscreen ? "Exit fullscreen display" : "Enter fullscreen display",
    },
    pointerLockButton: {
      hidden: !(isVirtio && pointerLockSupported),
      label: effectivePointerLocked ? "Mouse Locked" : "Lock Mouse",
      active: effectivePointerLocked,
      ariaPressed: effectivePointerLocked,
      title: effectivePointerLocked
        ? "Release mouse lock (Esc)"
        : "Lock mouse inside guest display (Esc to unlock)",
      ariaLabel: effectivePointerLocked
        ? "Unlock mouse pointer"
        : "Lock mouse pointer inside guest display",
    },
  };
}
