import assert from "node:assert/strict";
import test from "node:test";
import {
  DISPLAY_MODE,
  computeFittedCanvasSize,
  computeGpuDisplayUiState,
  parseDisplayModeParam,
} from "../src/display-layout.js";
import { VIRTIO_ABS_MAX, computeCanvasAbsTablet } from "../src/virtio-input.js";

test("parseDisplayModeParam recognizes expand and falls back to normal", () => {
  assert.equal(parseDisplayModeParam("?uefi=1&display=expand"), DISPLAY_MODE.EXPAND);
  assert.equal(parseDisplayModeParam("?display=expanded"), DISPLAY_MODE.EXPAND);
  assert.equal(parseDisplayModeParam("?display=EXPAND"), DISPLAY_MODE.EXPAND);
  assert.equal(parseDisplayModeParam("?display=split"), DISPLAY_MODE.NORMAL);
  assert.equal(parseDisplayModeParam("?display=normal"), DISPLAY_MODE.NORMAL);
  assert.equal(parseDisplayModeParam(""), DISPLAY_MODE.NORMAL);
  assert.equal(parseDisplayModeParam("?uefi=1&ram=8192"), DISPLAY_MODE.NORMAL);
});

test("computeFittedCanvasSize locks 16:9 1280x720 across split, expand, and fullscreen containers", () => {
  // Exact 1:1 fit in expanded 1440x960 Chrome window.
  assert.deepEqual(
    computeFittedCanvasSize({
      containerWidth: 1402,
      containerHeight: 720,
      contentWidth: 1280,
      contentHeight: 720,
      allowUpscale: true,
    }),
    { width: 1280, height: 720, scale: 1 },
  );

  // Split mode width-limited downscale (zero overflow, exact 16:9 within 0.5 px).
  const split = computeFittedCanvasSize({
    containerWidth: 900,
    containerHeight: 700,
    contentWidth: 1280,
    contentHeight: 720,
    allowUpscale: true,
  });
  assert.equal(split.width, 900);
  assert.equal(split.height, 506);
  assert.ok(split.width <= 900 && split.height <= 700);
  assert.ok(Math.abs(split.width / split.height - 1280 / 720) < 0.002);

  // Fullscreen 1080p height-limited upscale (1920x1046 below 34px bar).
  const full1080 = computeFittedCanvasSize({
    containerWidth: 1920,
    containerHeight: 1046,
    contentWidth: 1280,
    contentHeight: 720,
    allowUpscale: true,
  });
  assert.equal(full1080.height, 1046);
  assert.equal(full1080.width, 1860);
  assert.ok(full1080.width <= 1920 && full1080.height <= 1046);
  assert.ok(Math.abs(full1080.width / full1080.height - 1280 / 720) < 0.002);

  // Fullscreen 1440p height-limited upscale (2560x1406).
  const full1440 = computeFittedCanvasSize({
    containerWidth: 2560,
    containerHeight: 1406,
    contentWidth: 1280,
    contentHeight: 720,
    allowUpscale: true,
  });
  assert.equal(full1440.height, 1406);
  assert.equal(full1440.width, 2500);
  assert.ok(full1440.width <= 2560 && full1440.height <= 1406);

  // allowUpscale=false preserves 1:1 native dimensions when container is larger.
  assert.deepEqual(
    computeFittedCanvasSize({
      containerWidth: 1600,
      containerHeight: 900,
      contentWidth: 512,
      contentHeight: 512,
      allowUpscale: false,
    }),
    { width: 512, height: 512, scale: 1 },
  );

  // Invalid or zero inputs fail closed.
  assert.deepEqual(
    computeFittedCanvasSize({
      containerWidth: 0,
      containerHeight: 720,
      contentWidth: 1280,
      contentHeight: 720,
    }),
    { width: 0, height: 0, scale: 0 },
  );
  assert.deepEqual(
    computeFittedCanvasSize({
      containerWidth: NaN,
      containerHeight: 720,
      contentWidth: 1280,
      contentHeight: 720,
    }),
    { width: 0, height: 0, scale: 0 },
  );
});

test("fitted canvas geometry keeps VirtIO tablet pointer mapping exact at corners and close button", () => {
  for (const [containerWidth, containerHeight, borderPx] of [
    [900, 700, 1],
    [1402, 720, 0],
    [1920, 1046, 0],
  ]) {
    const fitted = computeFittedCanvasSize({
      containerWidth: containerWidth - borderPx * 2,
      containerHeight: containerHeight - borderPx * 2,
      contentWidth: 1280,
      contentHeight: 720,
      allowUpscale: true,
    });
    const left = Math.round((containerWidth - (fitted.width + borderPx * 2)) / 2);
    const top = Math.round((containerHeight - (fitted.height + borderPx * 2)) / 2);
    const mockCanvas = {
      clientLeft: borderPx,
      clientTop: borderPx,
      clientWidth: fitted.width,
      clientHeight: fitted.height,
      offsetWidth: fitted.width + borderPx * 2,
      offsetHeight: fitted.height + borderPx * 2,
      getBoundingClientRect: () => ({
        left,
        top,
        width: fitted.width + borderPx * 2,
        height: fitted.height + borderPx * 2,
      }),
    };

    const contentLeft = left + borderPx;
    const contentTop = top + borderPx;
    assert.deepEqual(computeCanvasAbsTablet(mockCanvas, contentLeft, contentTop), {
      xAbs: 0,
      yAbs: 0,
    });
    assert.deepEqual(
      computeCanvasAbsTablet(mockCanvas, contentLeft + fitted.width, contentTop + fitted.height),
      { xAbs: VIRTIO_ABS_MAX, yAbs: VIRTIO_ABS_MAX },
    );
    // Target guest pixel (1256, 16) = top-right window Close X in 1280x720.
    const clickX = contentLeft + (1256 / 1280) * fitted.width;
    const clickY = contentTop + (16 / 720) * fitted.height;
    const mapped = computeCanvasAbsTablet(mockCanvas, clickX, clickY);
    assert.equal(mapped.xAbs, Math.round((1256 / 1280) * VIRTIO_ABS_MAX));
    assert.equal(mapped.yAbs, Math.round((16 / 720) * VIRTIO_ABS_MAX));
  }
});

test("computeGpuDisplayUiState synchronizes Expand/Split and Fullscreen/Exit Full states", () => {
  // Hidden canvas never keeps stage expanded even if expanded flag was requested.
  const hidden = computeGpuDisplayUiState({
    visible: false,
    expanded: true,
    fullscreen: false,
    fullscreenSupported: true,
  });
  assert.equal(hidden.stageExpandedClass, false);
  assert.equal(hidden.expandButton.label, "Expand");
  assert.equal(hidden.expandButton.ariaPressed, false);

  // Visible + expanded toggles button to Split and enables stage expansion.
  const expanded = computeGpuDisplayUiState({
    visible: true,
    expanded: true,
    fullscreen: false,
    fullscreenSupported: true,
  });
  assert.equal(expanded.stageExpandedClass, true);
  assert.equal(expanded.appExpandedClass, true);
  assert.equal(expanded.expandButton.label, "Split");
  assert.equal(expanded.expandButton.active, true);
  assert.equal(expanded.expandButton.ariaPressed, true);
  assert.equal(expanded.fullscreenButton.label, "Fullscreen");
  assert.equal(expanded.fullscreenButton.hidden, false);

  // Visible + fullscreen toggles button to Exit Full.
  const full = computeGpuDisplayUiState({
    visible: true,
    expanded: false,
    fullscreen: true,
    fullscreenSupported: true,
  });
  assert.equal(full.effectiveFullscreen, true);
  assert.equal(full.fullscreenButton.label, "Exit Full");
  assert.equal(full.fullscreenButton.active, true);
  assert.equal(full.fullscreenButton.ariaPressed, true);
  assert.equal(full.expandButton.label, "Expand");

  // Unsupported Fullscreen API hides the fullscreen button cleanly.
  const noFs = computeGpuDisplayUiState({
    visible: true,
    expanded: false,
    fullscreen: false,
    fullscreenSupported: false,
  });
  assert.equal(noFs.fullscreenButton.hidden, true);
});

test("computeGpuDisplayUiState hides host cursor for active VirtIO frames and manages Lock Mouse state", () => {
  // Non-VirtIO Metal 3D canvas keeps host cursor visible and hides Lock Mouse button.
  const metal3d = computeGpuDisplayUiState({
    visible: true,
    virtioInput: false,
    hasFrames: true,
    pointerLocked: false,
    pointerLockSupported: true,
  });
  assert.equal(metal3d.hideHostCursor, false);
  assert.equal(metal3d.pointerLockButton.hidden, true);

  // VirtIO guest before first frame keeps host cursor visible over boot overlay.
  const booting = computeGpuDisplayUiState({
    visible: true,
    virtioInput: true,
    hasFrames: false,
    pointerLocked: false,
    pointerLockSupported: true,
  });
  assert.equal(booting.hideHostCursor, false);
  assert.equal(booting.pointerLockButton.hidden, false);
  assert.equal(booting.pointerLockButton.label, "Lock Mouse");
  assert.equal(booting.pointerLockButton.active, false);

  // Active VirtIO frames hide host cursor in both windowed and fullscreen modes.
  const windowed = computeGpuDisplayUiState({
    visible: true,
    virtioInput: true,
    hasFrames: true,
    fullscreen: false,
    pointerLocked: false,
    pointerLockSupported: true,
  });
  assert.equal(windowed.hideHostCursor, true);
  assert.equal(windowed.effectivePointerLocked, false);
  assert.equal(windowed.pointerLockButton.label, "Lock Mouse");

  // Active pointer lock updates button state cleanly.
  const locked = computeGpuDisplayUiState({
    visible: true,
    virtioInput: true,
    hasFrames: true,
    fullscreen: true,
    pointerLocked: true,
    pointerLockSupported: true,
  });
  assert.equal(locked.hideHostCursor, true);
  assert.equal(locked.effectivePointerLocked, true);
  assert.equal(locked.pointerLockButton.label, "Mouse Locked");
  assert.equal(locked.pointerLockButton.active, true);
  assert.equal(locked.pointerLockButton.ariaPressed, true);

  // Unsupported Pointer Lock API hides the button without disabling cursor hiding.
  const noLock = computeGpuDisplayUiState({
    visible: true,
    virtioInput: true,
    hasFrames: true,
    pointerLocked: false,
    pointerLockSupported: false,
  });
  assert.equal(noLock.hideHostCursor, true);
  assert.equal(noLock.pointerLockButton.hidden, true);
});
