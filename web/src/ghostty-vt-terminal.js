/**
 * Official libghostty-vt 1.1 WebAssembly terminal engine and HiDPI Canvas2D renderer.
 *
 * Uses Ghostty's frozen C ABI (ghostty-org/ghostty libghostty-vt wasm32-freestanding):
 * - Native dirty render-state (`ghostty_render_state_*` + `CELLS_RAW` bulk reads)
 * - Native binary terminal state snapshots (`ghostty_snapshot_encode_alloc` /
 *   `ghostty_snapshot_decoder_*`) for bit-exact fork, branch switch, and OPFS resume
 * - Native key & paste encoding (`ghostty_key_encoder_*`, `ghostty_paste_encode`)
 * - Native selection & plain-text formatting (`ghostty_terminal_select_*`,
 *   `ghostty_formatter_*`)
 * - Event-driven coalesced RAF + visibility-aware cursor blink (~0% idle CPU)
 *
 * SPDX-License-Identifier: Apache-2.0
 */

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder("utf-8", { fatal: false });

export const GHOSTTY_VT_CONSTANTS = Object.freeze({
  RESULT_SUCCESS: 0,
  RESULT_OUT_OF_SPACE: -3,
  RESULT_NO_VALUE: -4,

  TERM_OPT_COLOR_FOREGROUND: 12,
  TERM_OPT_COLOR_BACKGROUND: 13,
  TERM_OPT_COLOR_CURSOR: 14,
  TERM_OPT_COLOR_PALETTE: 15,
  TERM_OPT_SELECTION: 22,
  TERM_OPT_DEFAULT_CURSOR_STYLE: 23,
  TERM_OPT_DEFAULT_CURSOR_BLINK: 24,
  TERM_OPT_SCROLLBACK_MAX_LINES: 29,

  TERM_DATA_COLS: 1,
  TERM_DATA_ROWS: 2,
  TERM_DATA_CURSOR_X: 3,
  TERM_DATA_CURSOR_Y: 4,
  TERM_DATA_ACTIVE_SCREEN: 6,
  TERM_DATA_CURSOR_VISIBLE: 7,
  TERM_DATA_SCROLLBAR: 9,
  TERM_DATA_TOTAL_ROWS: 14,
  TERM_DATA_SCROLLBACK_ROWS: 15,
  TERM_DATA_MODE: 37,

  SCROLL_TOP: 0,
  SCROLL_BOTTOM: 1,
  SCROLL_DELTA: 2,
  SCROLL_ROW: 3,

  RS_DATA_COLS: 1,
  RS_DATA_ROWS: 2,
  RS_DATA_DIRTY: 3,
  RS_DATA_ROW_ITERATOR: 4,
  RS_DATA_CURSOR: 18,
  RS_DATA_COLORS: 19,

  RS_DIRTY_FALSE: 0,
  RS_DIRTY_PARTIAL: 1,
  RS_DIRTY_FULL: 2,

  RS_ROW_DATA_DIRTY: 1,
  RS_ROW_DATA_CELLS: 3,
  RS_ROW_DATA_SELECTION: 4,
  RS_ROW_DATA_CELLS_RAW: 5,

  RS_CELLS_DATA_STYLE: 2,
  RS_CELLS_DATA_GRAPHEMES_UTF8: 9,

  CELL_CONTENT_CODEPOINT: 0,
  CELL_CONTENT_GRAPHEME: 1,
  CELL_CONTENT_BG_PALETTE: 2,
  CELL_CONTENT_BG_RGB: 3,

  CELL_WIDE_NARROW: 0,
  CELL_WIDE_WIDE: 1,
  CELL_WIDE_SPACER_TAIL: 2,
  CELL_WIDE_SPACER_HEAD: 3,

  STYLE_COLOR_NONE: 0,
  STYLE_COLOR_PALETTE: 1,
  STYLE_COLOR_RGB: 2,

  STYLE_FLAG_BOLD: 1 << 0,
  STYLE_FLAG_ITALIC: 1 << 1,
  STYLE_FLAG_FAINT: 1 << 2,
  STYLE_FLAG_BLINK: 1 << 3,
  STYLE_FLAG_INVERSE: 1 << 4,
  STYLE_FLAG_INVISIBLE: 1 << 5,
  STYLE_FLAG_STRIKETHROUGH: 1 << 6,
  STYLE_FLAG_OVERLINE: 1 << 7,
  STYLE_UNDERLINE_SHIFT: 8,
  STYLE_UNDERLINE_MASK: 0x7 << 8,

  UNDERLINE_NONE: 0,
  UNDERLINE_SINGLE: 1,
  UNDERLINE_DOUBLE: 2,
  UNDERLINE_CURLY: 3,
  UNDERLINE_DOTTED: 4,
  UNDERLINE_DASHED: 5,

  CURSOR_STYLE_BAR: 0,
  CURSOR_STYLE_BLOCK: 1,
  CURSOR_STYLE_UNDERLINE: 2,
  CURSOR_STYLE_BLOCK_HOLLOW: 3,

  POINT_TAG_ACTIVE: 0,
  POINT_TAG_VIEWPORT: 1,
  POINT_TAG_SCREEN: 2,
  POINT_TAG_HISTORY: 3,

  FMT_OPT_EMIT: 1,
  FMT_OPT_UNWRAP: 2,
  FMT_OPT_TRIM: 3,
  FMT_OPT_SELECTION: 4,
  FMT_FORMAT_PLAIN: 0,
  FMT_FORMAT_VT: 1,

  KEY_ACTION_RELEASE: 0,
  KEY_ACTION_PRESS: 1,
  KEY_ACTION_REPEAT: 2,

  MOD_SHIFT: 1 << 0,
  MOD_CTRL: 1 << 1,
  MOD_ALT: 1 << 2,
  MOD_SUPER: 1 << 3,
  MOD_CAPS_LOCK: 1 << 4,
  MOD_NUM_LOCK: 1 << 5,
  MOD_SHIFT_SIDE: 1 << 6,
  MOD_CTRL_SIDE: 1 << 7,
  MOD_ALT_SIDE: 1 << 8,
  MOD_SUPER_SIDE: 1 << 9,

  MODE_BRACKETED_PASTE: 2004,
  SNAPSHOT_MAGIC: "GHOSTSNP",

  SIZEOF_RS_CURSOR: 20,
  SIZEOF_RS_COLORS: 784,
  SIZEOF_RS_ROW_SELECTION: 8,
  SIZEOF_STYLE: 16,
  SIZEOF_SCROLLBAR: 24,
  SIZEOF_SCROLL_VIEWPORT: 24,
  SIZEOF_POINT: 24,
  SIZEOF_SELECTION: 20,
  SIZEOF_SELECT_WORD_OPTS: 20,
  SIZEOF_SELECT_LINE_OPTS: 24,
});

const C = GHOSTTY_VT_CONSTANTS;

const DOM_CODE_TO_GHOSTTY_KEY = Object.freeze({
  Backquote: 1,
  Backslash: 2,
  BracketLeft: 3,
  BracketRight: 4,
  Comma: 5,
  Digit0: 6,
  Digit1: 7,
  Digit2: 8,
  Digit3: 9,
  Digit4: 10,
  Digit5: 11,
  Digit6: 12,
  Digit7: 13,
  Digit8: 14,
  Digit9: 15,
  Equal: 16,
  IntlBackslash: 17,
  IntlRo: 18,
  IntlYen: 19,
  KeyA: 20,
  KeyB: 21,
  KeyC: 22,
  KeyD: 23,
  KeyE: 24,
  KeyF: 25,
  KeyG: 26,
  KeyH: 27,
  KeyI: 28,
  KeyJ: 29,
  KeyK: 30,
  KeyL: 31,
  KeyM: 32,
  KeyN: 33,
  KeyO: 34,
  KeyP: 35,
  KeyQ: 36,
  KeyR: 37,
  KeyS: 38,
  KeyT: 39,
  KeyU: 40,
  KeyV: 41,
  KeyW: 42,
  KeyX: 43,
  KeyY: 44,
  KeyZ: 45,
  Minus: 46,
  Period: 47,
  Quote: 48,
  Semicolon: 49,
  Slash: 50,
  AltLeft: 51,
  AltRight: 52,
  Backspace: 53,
  CapsLock: 54,
  ContextMenu: 55,
  ControlLeft: 56,
  ControlRight: 57,
  Enter: 58,
  MetaLeft: 59,
  MetaRight: 60,
  ShiftLeft: 61,
  ShiftRight: 62,
  Space: 63,
  Tab: 64,
  Convert: 65,
  KanaMode: 66,
  NonConvert: 67,
  Delete: 68,
  End: 69,
  Help: 70,
  Home: 71,
  Insert: 72,
  PageDown: 73,
  PageUp: 74,
  ArrowDown: 75,
  ArrowLeft: 76,
  ArrowRight: 77,
  ArrowUp: 78,
  NumLock: 79,
  Numpad0: 80,
  Numpad1: 81,
  Numpad2: 82,
  Numpad3: 83,
  Numpad4: 84,
  Numpad5: 85,
  Numpad6: 86,
  Numpad7: 87,
  Numpad8: 88,
  Numpad9: 89,
  NumpadAdd: 90,
  NumpadBackspace: 91,
  NumpadClear: 92,
  NumpadClearEntry: 93,
  NumpadComma: 94,
  NumpadDecimal: 95,
  NumpadDivide: 96,
  NumpadEnter: 97,
  NumpadEqual: 98,
  NumpadMultiply: 104,
  NumpadParenLeft: 105,
  NumpadParenRight: 106,
  NumpadSubtract: 107,
  Escape: 120,
  F1: 121,
  F2: 122,
  F3: 123,
  F4: 124,
  F5: 125,
  F6: 126,
  F7: 127,
  F8: 128,
  F9: 129,
  F10: 130,
  F11: 131,
  F12: 132,
  F13: 133,
  F14: 134,
  F15: 135,
  F16: 136,
  F17: 137,
  F18: 138,
  F19: 139,
  F20: 140,
  F21: 141,
  F22: 142,
  F23: 143,
  F24: 144,
  PrintScreen: 148,
  ScrollLock: 149,
  Pause: 150,
});

const UNSHIFTED_CODEPOINT_BY_CODE = Object.freeze({
  Backquote: 0x60,
  Backslash: 0x5c,
  BracketLeft: 0x5b,
  BracketRight: 0x5d,
  Comma: 0x2c,
  Equal: 0x3d,
  Minus: 0x2d,
  Period: 0x2e,
  Quote: 0x27,
  Semicolon: 0x3b,
  Slash: 0x2f,
  Space: 0x20,
});

const MODIFIER_ONLY_KEYS = new Set([
  "Shift",
  "Control",
  "Alt",
  "Meta",
  "CapsLock",
  "NumLock",
  "ScrollLock",
  "AltGraph",
  "OS",
]);

const DEFAULT_ANSI_16 = Object.freeze([
  "#191917",
  "#ff7b66",
  "#6ee09c",
  "#f8c446",
  "#7aa7ff",
  "#d69bff",
  "#6fd6d6",
  "#f4f2ee",
  "#5c5852",
  "#ff9b8a",
  "#8eedb4",
  "#ffd66e",
  "#9dc0ff",
  "#e4bcff",
  "#96e5e5",
  "#ffffff",
]);

const THEME_ANSI_KEYS = Object.freeze([
  "black",
  "red",
  "green",
  "yellow",
  "blue",
  "magenta",
  "cyan",
  "white",
  "brightBlack",
  "brightRed",
  "brightGreen",
  "brightYellow",
  "brightBlue",
  "brightMagenta",
  "brightCyan",
  "brightWhite",
]);

/**
 * Parse a CSS hex color (`#rgb` or `#rrggbb`) into `[r, g, b]`.
 *
 * @param {string | undefined | null} hex
 * @param {[number, number, number]} [fallback]
 * @returns {[number, number, number]}
 */
export function parseHexRgb(hex, fallback = [0, 0, 0]) {
  if (typeof hex !== "string") return fallback;
  const s = hex.trim();
  if (s.length === 7 && s[0] === "#") {
    const r = Number.parseInt(s.slice(1, 3), 16);
    const g = Number.parseInt(s.slice(3, 5), 16);
    const b = Number.parseInt(s.slice(5, 7), 16);
    if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
      return [r, g, b];
    }
  } else if (s.length === 4 && s[0] === "#") {
    const r = Number.parseInt(s[1] + s[1], 16);
    const g = Number.parseInt(s[2] + s[2], 16);
    const b = Number.parseInt(s[3] + s[3], 16);
    if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
      return [r, g, b];
    }
  }
  return fallback;
}

/**
 * Format `[r, g, b]` as a CSS rgb() string.
 */
function rgbCss(r, g, b) {
  return `rgb(${r},${g},${b})`;
}

/**
 * Build a 256-entry RGB palette (768 bytes) combining theme ANSI 0..15 with the
 * standard xterm 6x6x6 color cube (16..231) and 24-step grayscale ramp (232..255).
 *
 * @param {Record<string, string>} [theme]
 * @returns {Uint8Array}
 */
export function buildDefaultPalette256(theme = {}) {
  const pal = new Uint8Array(256 * 3);
  for (let i = 0; i < 16; i++) {
    const key = THEME_ANSI_KEYS[i];
    const [r, g, b] = parseHexRgb(theme?.[key], parseHexRgb(DEFAULT_ANSI_16[i]));
    pal[i * 3] = r;
    pal[i * 3 + 1] = g;
    pal[i * 3 + 2] = b;
  }
  const steps = [0, 95, 135, 175, 215, 255];
  let idx = 16;
  for (let r = 0; r < 6; r++) {
    for (let g = 0; g < 6; g++) {
      for (let b = 0; b < 6; b++) {
        pal[idx * 3] = steps[r];
        pal[idx * 3 + 1] = steps[g];
        pal[idx * 3 + 2] = steps[b];
        idx++;
      }
    }
  }
  for (let i = 0; i < 24; i++) {
    const v = 8 + i * 10;
    pal[idx * 3] = v;
    pal[idx * 3 + 1] = v;
    pal[idx * 3 + 2] = v;
    idx++;
  }
  return pal;
}

/**
 * Map a W3C `KeyboardEvent.code` string to a `GhosttyKey` enum value.
 *
 * @param {string | undefined} code
 * @returns {number}
 */
export function mapDomCodeToGhosttyKey(code) {
  if (typeof code !== "string") return 0;
  return DOM_CODE_TO_GHOSTTY_KEY[code] || 0;
}

/**
 * Map a DOM KeyboardEvent's modifier flags to a `GhosttyMods` bitmask.
 *
 * @param {{ shiftKey?: boolean, ctrlKey?: boolean, altKey?: boolean, metaKey?: boolean, getModifierState?: (k: string) => boolean }} ev
 * @returns {number}
 */
export function buildGhosttyMods(ev) {
  let mods = 0;
  if (ev.shiftKey) mods |= C.MOD_SHIFT;
  if (ev.ctrlKey) mods |= C.MOD_CTRL;
  if (ev.altKey) mods |= C.MOD_ALT;
  if (ev.metaKey) mods |= C.MOD_SUPER;
  if (typeof ev.getModifierState === "function") {
    if (ev.getModifierState("CapsLock")) mods |= C.MOD_CAPS_LOCK;
    if (ev.getModifierState("NumLock")) mods |= C.MOD_NUM_LOCK;
  }
  return mods;
}

/**
 * Derive an unshifted Unicode codepoint from a physical `KeyboardEvent.code`.
 *
 * @param {string | undefined} code
 * @param {string | undefined} key
 * @returns {number}
 */
export function inferUnshiftedCodepoint(code, key) {
  if (typeof code === "string") {
    if (code.length === 4 && code.startsWith("Key")) {
      const ch = code.charCodeAt(3);
      if (ch >= 0x41 && ch <= 0x5a) return ch + 32; // lowercase ASCII
    }
    if (code.length === 6 && code.startsWith("Digit")) {
      const ch = code.charCodeAt(5);
      if (ch >= 0x30 && ch <= 0x39) return ch;
    }
    if (Object.prototype.hasOwnProperty.call(UNSHIFTED_CODEPOINT_BY_CODE, code)) {
      return UNSHIFTED_CODEPOINT_BY_CODE[code];
    }
  }
  if (typeof key === "string") {
    const cps = Array.from(key);
    if (cps.length === 1) {
      return cps[0].codePointAt(0) || 0;
    }
  }
  return 0;
}

/**
 * Check whether a byte buffer begins with the official libghostty-vt binary
 * snapshot magic header (`GHOSTSNP`).
 *
 * @param {unknown} bytes
 * @returns {boolean}
 */
export function isGhosttySnapshotBytes(bytes) {
  if (!(bytes instanceof Uint8Array) || bytes.byteLength < 8) return false;
  return (
    bytes[0] === 0x47 &&
    bytes[1] === 0x48 &&
    bytes[2] === 0x4f &&
    bytes[3] === 0x53 &&
    bytes[4] === 0x54 &&
    bytes[5] === 0x53 &&
    bytes[6] === 0x4e &&
    bytes[7] === 0x50
  );
}

/**
 * Low-level, DOM-independent wrapper around one `libghostty-vt` Wasm instance.
 * Safe to instantiate in both browser and Node.js unit tests.
 */
export class GhosttyVtEngine {
  /**
   * @param {WebAssembly.Module} wasmModule
   * @param {{
   *   cols?: number,
   *   rows?: number,
   *   scrollback?: number,
   *   cursorStyle?: "block" | "bar" | "underline",
   *   cursorBlink?: boolean,
   *   theme?: Record<string, string>,
   * }} [options]
   */
  constructor(wasmModule, options = {}) {
    if (!(wasmModule instanceof WebAssembly.Module)) {
      throw new TypeError("GhosttyVtEngine requires a compiled WebAssembly.Module");
    }
    this._inst = new WebAssembly.Instance(wasmModule, {});
    this._e = this._inst.exports;
    this._memBuf = null;
    this._u8View = null;
    this._dvView = null;
    this._disposed = false;

    this._cols = Math.max(1, Math.min(65535, Math.floor(options.cols || 80)));
    this._rows = Math.max(1, Math.min(65535, Math.floor(options.rows || 24)));
    this._scrollback = Math.max(0, Math.floor(options.scrollback ?? 5000));
    this._cursorStyle = options.cursorStyle || "block";
    this._cursorBlink = options.cursorBlink !== false;
    this._theme = options.theme ? { ...options.theme } : {};

    // Allocate reusable Wasm scratch buffers (freed in dispose()).
    this._slot = this._e.ghostty_wasm_alloc_opaque();
    if (!this._slot) throw new Error("libghostty-vt: out of memory allocating opaque slot");

    this._scratchSizes = [];
    this._s = {
      u32A: this._allocScratch(16),
      u32B: this._allocScratch(16),
      handleSlot: this._allocScratch(8),
      cellsView: this._allocScratch(8),
      style: this._allocScratch(C.SIZEOF_STYLE),
      cursor: this._allocScratch(C.SIZEOF_RS_CURSOR),
      colors: this._allocScratch(C.SIZEOF_RS_COLORS),
      rowSel: this._allocScratch(C.SIZEOF_RS_ROW_SELECTION),
      scrollbar: this._allocScratch(C.SIZEOF_SCROLLBAR),
      scrollVp: this._allocScratch(C.SIZEOF_SCROLL_VIEWPORT),
      pointA: this._allocScratch(C.SIZEOF_POINT),
      pointB: this._allocScratch(C.SIZEOF_POINT),
      selection: this._allocScratch(C.SIZEOF_SELECTION),
      selectOpts: this._allocScratch(C.SIZEOF_SELECT_LINE_OPTS),
      graphemeBuf: this._allocScratch(12),
      utf8Scratch: this._allocScratch(256),
      keyOut: this._allocScratch(128),
      keyStr: this._allocScratch(8),
      keyUtf8: this._allocScratch(64),
      palette: this._allocScratch(768),
      modeCfg: this._allocScratch(8),
    };

    // Create terminal + render state + iterators + key encoder.
    this._check(this._e.ghostty_terminal_new(0, this._slot, this._cols, this._rows), "terminal_new");
    this._term = this._e.ghostty_wasm_take_opaque(this._slot);

    this._check(this._e.ghostty_render_state_new(0, this._slot), "render_state_new");
    this._rs = this._e.ghostty_wasm_take_opaque(this._slot);

    this._check(this._e.ghostty_render_state_row_iterator_new(0, this._slot), "row_iter_new");
    this._rowIter = this._e.ghostty_wasm_take_opaque(this._slot);

    this._check(this._e.ghostty_render_state_row_cells_new(0, this._slot), "row_cells_new");
    this._rowCells = this._e.ghostty_wasm_take_opaque(this._slot);

    this._check(this._e.ghostty_key_encoder_new(0, this._slot), "key_encoder_new");
    this._keyEncoder = this._e.ghostty_wasm_take_opaque(this._slot);

    this._check(this._e.ghostty_key_event_new(0, this._slot), "key_event_new");
    this._keyEvent = this._e.ghostty_wasm_take_opaque(this._slot);

    // Cached CSS palette & default colors refreshed from GhosttyRenderStateColors.
    this._paletteCss = new Array(256);
    this._defaultFgCss = "#f4f2ee";
    this._defaultBgCss = "#050505";
    this._cursorCss = "#f8c446";
    this._hasSelection = false;
    this._selectionValid = false;
    this._colorsLoaded = false;
    this._version = this._readVersionString();

    this._applyTerminalDefaults();
  }

  _allocScratch(len) {
    const ptr = this._e.ghostty_wasm_alloc(len);
    if (!ptr) throw new Error(`libghostty-vt: out of memory allocating ${len} bytes`);
    this._scratchSizes.push([ptr, len]);
    return ptr;
  }

  _u8() {
    const buf = this._e.memory.buffer;
    if (buf !== this._memBuf) {
      this._memBuf = buf;
      this._u8View = new Uint8Array(buf);
      this._dvView = new DataView(buf);
    }
    return this._u8View;
  }

  _dv() {
    const buf = this._e.memory.buffer;
    if (buf !== this._memBuf) {
      this._memBuf = buf;
      this._u8View = new Uint8Array(buf);
      this._dvView = new DataView(buf);
    }
    return this._dvView;
  }

  _check(rc, label) {
    if (rc !== C.RESULT_SUCCESS) {
      throw new Error(`libghostty-vt ${label} failed (rc=${rc})`);
    }
  }

  _readVersionString() {
    if (typeof this._e.ghostty_version !== "function") return "unknown";
    const ptr = this._e.ghostty_version();
    if (!ptr) return "unknown";
    const mem = this._u8();
    let end = ptr;
    while (end < mem.length && mem[end] !== 0) end++;
    return textDecoder.decode(mem.subarray(ptr, end));
  }

  _applyTerminalDefaults() {
    if (this._disposed) return;
    const dv = this._dv();
    // Scrollback lines
    dv.setUint32(this._s.u32A, this._scrollback, true);
    this._e.ghostty_terminal_set(this._term, C.TERM_OPT_SCROLLBACK_MAX_LINES, this._s.u32A);

    // Default cursor style & blink
    const styleEnum =
      this._cursorStyle === "bar"
        ? C.CURSOR_STYLE_BAR
        : this._cursorStyle === "underline"
          ? C.CURSOR_STYLE_UNDERLINE
          : C.CURSOR_STYLE_BLOCK;
    dv.setInt32(this._s.u32A, styleEnum, true);
    this._e.ghostty_terminal_set(this._term, C.TERM_OPT_DEFAULT_CURSOR_STYLE, this._s.u32A);
    this._u8()[this._s.u32A] = this._cursorBlink ? 1 : 0;
    this._e.ghostty_terminal_set(this._term, C.TERM_OPT_DEFAULT_CURSOR_BLINK, this._s.u32A);

    this.setTheme(this._theme);
  }

  get version() {
    return this._version;
  }

  get cols() {
    return this._cols;
  }

  get rows() {
    return this._rows;
  }

  get disposed() {
    return this._disposed;
  }

  get defaultFgCss() {
    return this._defaultFgCss;
  }

  get defaultBgCss() {
    return this._defaultBgCss;
  }

  get cursorCss() {
    return this._cursorCss;
  }

  get paletteCss() {
    return this._paletteCss;
  }

  setTheme(theme = {}) {
    if (this._disposed) return;
    this._theme = { ...theme };
    const fg = parseHexRgb(theme.foreground, [0xf4, 0xf2, 0xee]);
    const bg = parseHexRgb(theme.background, [0x05, 0x05, 0x05]);
    const cur = parseHexRgb(theme.cursor, [0xf8, 0xc4, 0x46]);
    const pal = buildDefaultPalette256(theme);

    this._u8().set(fg, this._s.u32A);
    this._e.ghostty_terminal_set(this._term, C.TERM_OPT_COLOR_FOREGROUND, this._s.u32A);
    this._u8().set(bg, this._s.u32A);
    this._e.ghostty_terminal_set(this._term, C.TERM_OPT_COLOR_BACKGROUND, this._s.u32A);
    this._u8().set(cur, this._s.u32A);
    this._e.ghostty_terminal_set(this._term, C.TERM_OPT_COLOR_CURSOR, this._s.u32A);
    this._u8().set(pal, this._s.palette);
    this._e.ghostty_terminal_set(this._term, C.TERM_OPT_COLOR_PALETTE, this._s.palette);

    this._defaultFgCss = rgbCss(fg[0], fg[1], fg[2]);
    this._defaultBgCss = rgbCss(bg[0], bg[1], bg[2]);
    this._cursorCss = rgbCss(cur[0], cur[1], cur[2]);
    for (let i = 0; i < 256; i++) {
      this._paletteCss[i] = rgbCss(pal[i * 3], pal[i * 3 + 1], pal[i * 3 + 2]);
    }
    this._colorsLoaded = false;
  }

  /**
   * Feed VT/UTF-8 bytes or string into the terminal parser.
   *
   * @param {string | Uint8Array} data
   */
  write(data) {
    if (this._disposed || data === null || data === undefined) return;
    const bytes = data instanceof Uint8Array ? data : textEncoder.encode(String(data));
    if (bytes.byteLength === 0) return;
    const ptr = this._e.ghostty_wasm_alloc(bytes.byteLength);
    if (!ptr) throw new Error("libghostty-vt: out of memory writing VT data");
    try {
      this._u8().set(bytes, ptr);
      this._e.ghostty_terminal_vt_write(this._term, ptr, bytes.byteLength);
    } finally {
      this._e.ghostty_wasm_free(ptr, bytes.byteLength);
    }
  }

  writeln(data = "") {
    this.write(String(data) + "\r\n");
  }

  /**
   * Perform full terminal reset (RIS), preserving dimensions and theme.
   */
  reset() {
    if (this._disposed) return;
    this._e.ghostty_terminal_reset(this._term);
    this._hasSelection = false;
    this._selectionValid = false;
    this._applyTerminalDefaults();
  }

  /**
   * Clear screen and scrollback and move cursor home.
   */
  clear() {
    if (this._disposed) return;
    this.write("\x1b[3J\x1b[2J\x1b[H");
    this.clearSelection();
  }

  /**
   * Resize terminal grid (primary screen reflows automatically).
   *
   * @param {number} cols
   * @param {number} rows
   */
  resize(cols, rows) {
    if (this._disposed) return;
    const c = Math.max(1, Math.min(65535, Math.floor(cols)));
    const r = Math.max(1, Math.min(65535, Math.floor(rows)));
    if (c === this._cols && r === this._rows) return;
    this._check(this._e.ghostty_terminal_resize(this._term, c, r), "terminal_resize");
    this._cols = c;
    this._rows = r;
  }

  /**
   * Scroll viewport by `delta` rows (negative scrolls up into history).
   */
  scrollLines(delta) {
    if (this._disposed || !delta) return;
    this._u8().fill(0, this._s.scrollVp, this._s.scrollVp + C.SIZEOF_SCROLL_VIEWPORT);
    this._dv().setInt32(this._s.scrollVp, C.SCROLL_DELTA, true);
    this._dv().setInt32(this._s.scrollVp + 8, Math.trunc(delta), true);
    this._e.ghostty_terminal_scroll_viewport(this._term, this._s.scrollVp);
  }

  scrollToTop() {
    if (this._disposed) return;
    this._u8().fill(0, this._s.scrollVp, this._s.scrollVp + C.SIZEOF_SCROLL_VIEWPORT);
    this._dv().setInt32(this._s.scrollVp, C.SCROLL_TOP, true);
    this._e.ghostty_terminal_scroll_viewport(this._term, this._s.scrollVp);
  }

  scrollToBottom() {
    if (this._disposed) return;
    this._u8().fill(0, this._s.scrollVp, this._s.scrollVp + C.SIZEOF_SCROLL_VIEWPORT);
    this._dv().setInt32(this._s.scrollVp, C.SCROLL_BOTTOM, true);
    this._e.ghostty_terminal_scroll_viewport(this._term, this._s.scrollVp);
  }

  /**
   * Query scrollbar state (`total`, `offset`, `len` in rows).
   */
  getScrollbar() {
    if (this._disposed) return { total: 0, offset: 0, len: 0 };
    const rc = this._e.ghostty_terminal_get(this._term, C.TERM_DATA_SCROLLBAR, this._s.scrollbar);
    if (rc !== C.RESULT_SUCCESS) return { total: this._rows, offset: 0, len: this._rows };
    const dv = this._dv();
    return {
      total: Number(dv.getBigUint64(this._s.scrollbar, true)),
      offset: Number(dv.getBigUint64(this._s.scrollbar + 8, true)),
      len: Number(dv.getBigUint64(this._s.scrollbar + 16, true)),
    };
  }

  /**
   * Query a DEC/ANSI terminal mode (e.g. `C.MODE_BRACKETED_PASTE`).
   */
  getMode(mode) {
    if (this._disposed) return false;
    const dv = this._dv();
    dv.setUint16(this._s.modeCfg, mode & 0xffff, true);
    this._u8()[this._s.modeCfg + 2] = 0;
    const rc = this._e.ghostty_terminal_get(this._term, C.TERM_DATA_MODE, this._s.modeCfg);
    if (rc !== C.RESULT_SUCCESS) return false;
    return this._u8()[this._s.modeCfg + 2] !== 0;
  }

  /**
   * Refresh render state from the terminal and inspect dirty status, dimensions,
   * cursor, and colors.
   */
  updateRenderState() {
    if (this._disposed) {
      return {
        dirty: C.RS_DIRTY_FALSE,
        cols: 0,
        rows: 0,
        cursor: { visible: false, viewportHasValue: false, x: 0, y: 0, style: C.CURSOR_STYLE_BLOCK, blinking: false, wideTail: false },
      };
    }
    this._check(this._e.ghostty_render_state_update(this._rs, this._term), "render_state_update");

    this._check(this._e.ghostty_render_state_get(this._rs, C.RS_DATA_DIRTY, this._s.u32A), "rs_get DIRTY");
    const dirty = this._dv().getInt32(this._s.u32A, true);

    this._check(this._e.ghostty_render_state_get(this._rs, C.RS_DATA_COLS, this._s.u32A), "rs_get COLS");
    const cols = this._dv().getUint16(this._s.u32A, true);
    this._check(this._e.ghostty_render_state_get(this._rs, C.RS_DATA_ROWS, this._s.u32A), "rs_get ROWS");
    const rows = this._dv().getUint16(this._s.u32A, true);

    this._dv().setUint32(this._s.cursor, C.SIZEOF_RS_CURSOR, true);
    this._check(this._e.ghostty_render_state_get(this._rs, C.RS_DATA_CURSOR, this._s.cursor), "rs_get CURSOR");
    const u8 = this._u8();
    const dv = this._dv();
    const cursor = {
      viewportHasValue: u8[this._s.cursor + 4] !== 0,
      x: dv.getUint16(this._s.cursor + 6, true),
      y: dv.getUint16(this._s.cursor + 8, true),
      wideTail: u8[this._s.cursor + 10] !== 0,
      visible: u8[this._s.cursor + 11] !== 0,
      blinking: u8[this._s.cursor + 12] !== 0,
      passwordInput: u8[this._s.cursor + 13] !== 0,
      style: dv.getInt32(this._s.cursor + 16, true),
    };

    if (!this._colorsLoaded || dirty === C.RS_DIRTY_FULL) {
      this._refreshRenderColors();
    }

    return { dirty, cols, rows, cursor };
  }

  _refreshRenderColors() {
    this._dv().setUint32(this._s.colors, C.SIZEOF_RS_COLORS, true);
    const rc = this._e.ghostty_render_state_get(this._rs, C.RS_DATA_COLORS, this._s.colors);
    if (rc !== C.RESULT_SUCCESS) return;
    const u8 = this._u8();
    const base = this._s.colors;
    this._defaultBgCss = rgbCss(u8[base + 4], u8[base + 5], u8[base + 6]);
    this._defaultFgCss = rgbCss(u8[base + 7], u8[base + 8], u8[base + 9]);
    if (u8[base + 13] !== 0) {
      this._cursorCss = rgbCss(u8[base + 10], u8[base + 11], u8[base + 12]);
    }
    const palOff = base + 14;
    for (let i = 0; i < 256; i++) {
      this._paletteCss[i] = rgbCss(
        u8[palOff + i * 3],
        u8[palOff + i * 3 + 1],
        u8[palOff + i * 3 + 2],
      );
    }
    this._colorsLoaded = true;
  }

  /**
   * Walk render-state rows and invoke `visitor(rowIndex, rowCtx)` for each row
   * that needs painting.
   *
   * When `dirtyOnly` is true (partial repaint) and `extraRows` is empty, uses
   * `ghostty_render_state_row_iterator_next_dirty()` directly in Wasm.
   * When `extraRows` (e.g. cursor/selection transition rows) are requested on a
   * partial frame, collects dirty rows + `extraRows` cleanly without repainting
   * clean rows.
   *
   * @param {{ dirtyOnly?: boolean, extraRows?: Set<number> | null }} opts
   * @param {(y: number, reader: GhosttyVtEngine) => void} visitor
   * @returns {number} Number of rows visited
   */
  forEachRenderRow({ dirtyOnly = false, extraRows = null } = {}, visitor) {
    if (this._disposed) return 0;
    this._dv().setUint32(this._s.handleSlot, this._rowIter, true);
    this._check(
      this._e.ghostty_render_state_get(this._rs, C.RS_DATA_ROW_ITERATOR, this._s.handleSlot),
      "rs_get ROW_ITERATOR",
    );

    let count = 0;
    if (dirtyOnly && (!extraRows || extraRows.size === 0)) {
      while (this._e.ghostty_render_state_row_iterator_next_dirty(this._rowIter, this._s.u32A)) {
        const y = this._dv().getUint16(this._s.u32A, true);
        visitor(y, this);
        count++;
      }
      return count;
    }

    let y = 0;
    while (this._e.ghostty_render_state_row_iterator_next(this._rowIter)) {
      if (dirtyOnly) {
        let shouldVisit = extraRows !== null && extraRows.has(y);
        if (!shouldVisit) {
          this._e.ghostty_render_state_row_get(this._rowIter, C.RS_ROW_DATA_DIRTY, this._s.u32A);
          shouldVisit = this._u8()[this._s.u32A] !== 0;
        }
        if (shouldVisit) {
          visitor(y, this);
          count++;
        }
      } else {
        visitor(y, this);
        count++;
      }
      y++;
    }
    return count;
  }

  /**
   * Read the current row's raw packed `GhosttyCell` slice, optional selection
   * bounds `[selStart, selEnd]`, and prepare lazy per-row `rowCells` access.
   * Only valid inside a `forEachRenderRow` callback.
   */
  readCurrentRow() {
    this._check(
      this._e.ghostty_render_state_row_get(this._rowIter, C.RS_ROW_DATA_CELLS_RAW, this._s.cellsView),
      "row_get CELLS_RAW",
    );
    const dv = this._dv();
    const cellsPtr = dv.getUint32(this._s.cellsView, true);
    const cellsLen = dv.getUint32(this._s.cellsView + 4, true);

    let selStart = -1;
    let selEnd = -1;
    this._dv().setUint32(this._s.rowSel, C.SIZEOF_RS_ROW_SELECTION, true);
    const selRc = this._e.ghostty_render_state_row_get(
      this._rowIter,
      C.RS_ROW_DATA_SELECTION,
      this._s.rowSel,
    );
    if (selRc === C.RESULT_SUCCESS) {
      selStart = this._dv().getUint16(this._s.rowSel + 4, true);
      selEnd = this._dv().getUint16(this._s.rowSel + 6, true);
    }

    this._rowCellsBound = false;
    return { cellsPtr, cellsLen, selStart, selEnd };
  }

  _ensureRowCellsBound() {
    if (this._rowCellsBound) return;
    this._dv().setUint32(this._s.handleSlot, this._rowCells, true);
    this._check(
      this._e.ghostty_render_state_row_get(this._rowIter, C.RS_ROW_DATA_CELLS, this._s.handleSlot),
      "row_get CELLS",
    );
    this._rowCellsBound = true;
  }

  /**
   * Read the resolved `GhosttyStyle` for column `x` in the current row.
   */
  readCurrentRowCellStyle(x) {
    this._ensureRowCellsBound();
    this._check(this._e.ghostty_render_state_row_cells_select(this._rowCells, x), "row_cells_select");
    this._check(
      this._e.ghostty_render_state_row_cells_get(this._rowCells, C.RS_CELLS_DATA_STYLE, this._s.style),
      "row_cells_get STYLE",
    );
    const u8 = this._u8();
    const dv = this._dv();
    const off = this._s.style;
    const fgTag = u8[off];
    const fgCss =
      fgTag === C.STYLE_COLOR_PALETTE
        ? this._paletteCss[u8[off + 1]]
        : fgTag === C.STYLE_COLOR_RGB
          ? rgbCss(u8[off + 1], u8[off + 2], u8[off + 3])
          : null;
    const bgTag = u8[off + 4];
    const bgCss =
      bgTag === C.STYLE_COLOR_PALETTE
        ? this._paletteCss[u8[off + 5]]
        : bgTag === C.STYLE_COLOR_RGB
          ? rgbCss(u8[off + 5], u8[off + 6], u8[off + 7])
          : null;
    const ulTag = u8[off + 8];
    const ulCss =
      ulTag === C.STYLE_COLOR_PALETTE
        ? this._paletteCss[u8[off + 9]]
        : ulTag === C.STYLE_COLOR_RGB
          ? rgbCss(u8[off + 9], u8[off + 10], u8[off + 11])
          : null;
    const flags = dv.getUint16(off + 12, true);
    return {
      fgCss,
      bgCss,
      ulCss,
      flags,
      underline: (flags & C.STYLE_UNDERLINE_MASK) >>> C.STYLE_UNDERLINE_SHIFT,
    };
  }

  /**
   * Read the UTF-8 grapheme cluster string for column `x` in the current row.
   */
  readCurrentRowCellGrapheme(x) {
    this._ensureRowCellsBound();
    this._check(this._e.ghostty_render_state_row_cells_select(this._rowCells, x), "row_cells_select");
    const dv = this._dv();
    dv.setUint32(this._s.graphemeBuf, this._s.utf8Scratch, true);
    dv.setUint32(this._s.graphemeBuf + 4, 256, true);
    dv.setUint32(this._s.graphemeBuf + 8, 0, true);
    const rc = this._e.ghostty_render_state_row_cells_get(
      this._rowCells,
      C.RS_CELLS_DATA_GRAPHEMES_UTF8,
      this._s.graphemeBuf,
    );
    if (rc === C.RESULT_SUCCESS) {
      const len = this._dv().getUint32(this._s.graphemeBuf + 8, true);
      return textDecoder.decode(this._u8().subarray(this._s.utf8Scratch, this._s.utf8Scratch + len));
    }
    return "";
  }

  /**
   * Mark all dirty render-state flags as consumed after painting a frame.
   */
  cleanRenderState() {
    if (this._disposed) return;
    this._check(this._e.ghostty_render_state_clean(this._rs), "render_state_clean");
  }

  /**
   * Export the complete terminal state (primary + alternate screens, scrollback,
   * 24-bit styles, cursor, DEC modes, palette) as a binary `GHOSTSNP` snapshot.
   *
   * @returns {Uint8Array}
   */
  exportSnapshot() {
    if (this._disposed) return new Uint8Array(0);
    this._check(
      this._e.ghostty_snapshot_encode_alloc(this._term, 0, this._s.u32A, this._s.u32B),
      "snapshot_encode_alloc",
    );
    const ptr = this._dv().getUint32(this._s.u32A, true);
    const len = this._dv().getUint32(this._s.u32B, true);
    try {
      return this._u8().slice(ptr, ptr + len);
    } finally {
      this._e.ghostty_free(0, ptr, len);
    }
  }

  /**
   * Restore complete terminal state from a binary `GHOSTSNP` snapshot produced by
   * `exportSnapshot()`. Preserves viewport dimensions by reflowing to `(cols, rows)`
   * if the snapshot dimensions differ.
   *
   * @param {Uint8Array} bytes
   * @returns {{ cols: number, rows: number }}
   */
  restoreSnapshot(bytes) {
    if (this._disposed) throw new Error("libghostty-vt: terminal is disposed");
    if (!isGhosttySnapshotBytes(bytes)) {
      throw new Error("libghostty-vt: invalid binary terminal snapshot magic");
    }
    const inPtr = this._e.ghostty_wasm_alloc(bytes.byteLength);
    if (!inPtr) throw new Error("libghostty-vt: out of memory decoding snapshot");
    let dec = 0;
    try {
      this._u8().set(bytes, inPtr);
      this._check(
        this._e.ghostty_snapshot_decoder_new_buf(0, this._slot, inPtr, bytes.byteLength),
        "snapshot_decoder_new_buf",
      );
      dec = this._e.ghostty_wasm_take_opaque(this._slot);
      this._check(
        this._e.ghostty_snapshot_decoder_decode(dec, this._slot),
        "snapshot_decoder_decode",
      );
      const nextTerm = this._e.ghostty_wasm_take_opaque(this._slot);

      const oldTerm = this._term;
      this._term = nextTerm;
      this._e.ghostty_terminal_free(oldTerm);

      // Re-apply theme palette & scrollback cap, then reflow to current grid size.
      this._hasSelection = false;
      this._selectionValid = false;
      this._colorsLoaded = false;

      this._dv().setUint32(this._s.u32A, this._scrollback, true);
      this._e.ghostty_terminal_set(this._term, C.TERM_OPT_SCROLLBACK_MAX_LINES, this._s.u32A);
      this.setTheme(this._theme);

      this._e.ghostty_terminal_get(this._term, C.TERM_DATA_COLS, this._s.u32A);
      const snapCols = this._dv().getUint16(this._s.u32A, true);
      this._e.ghostty_terminal_get(this._term, C.TERM_DATA_ROWS, this._s.u32A);
      const snapRows = this._dv().getUint16(this._s.u32A, true);
      if (snapCols !== this._cols || snapRows !== this._rows) {
        this._check(
          this._e.ghostty_terminal_resize(this._term, this._cols, this._rows),
          "terminal_resize_after_restore",
        );
      }
      return { cols: this._cols, rows: this._rows };
    } finally {
      if (dec) this._e.ghostty_snapshot_decoder_free(dec);
      this._e.ghostty_wasm_free(inPtr, bytes.byteLength);
    }
  }

  /**
   * Format terminal content (or current selection) to plain text via
   * `ghostty_formatter_*`.
   *
   * @param {{ trim?: boolean, unwrap?: boolean, selectionOnly?: boolean, format?: number }} [opts]
   * @returns {string}
   */
  formatPlainText({ trim = true, unwrap = false, selectionOnly = false, format = C.FMT_FORMAT_PLAIN } = {}) {
    if (this._disposed) return "";
    if (selectionOnly && !this._selectionValid) return "";
    this._check(this._e.ghostty_formatter_terminal_new(0, this._slot, this._term), "formatter_new");
    const fmt = this._e.ghostty_wasm_take_opaque(this._slot);
    try {
      this._dv().setInt32(this._s.u32A, format, true);
      this._e.ghostty_formatter_set(fmt, C.FMT_OPT_EMIT, this._s.u32A);
      this._u8()[this._s.u32A] = trim ? 1 : 0;
      this._e.ghostty_formatter_set(fmt, C.FMT_OPT_TRIM, this._s.u32A);
      this._u8()[this._s.u32A] = unwrap ? 1 : 0;
      this._e.ghostty_formatter_set(fmt, C.FMT_OPT_UNWRAP, this._s.u32A);
      if (selectionOnly) {
        this._check(this._e.ghostty_formatter_set(fmt, C.FMT_OPT_SELECTION, this._s.selection), "formatter_set SEL");
      }
      this._check(
        this._e.ghostty_formatter_format_alloc(fmt, 0, this._s.u32A, this._s.u32B),
        "formatter_format_alloc",
      );
      const ptr = this._dv().getUint32(this._s.u32A, true);
      const len = this._dv().getUint32(this._s.u32B, true);
      try {
        return textDecoder.decode(this._u8().subarray(ptr, ptr + len));
      } finally {
        this._e.ghostty_free(0, ptr, len);
      }
    } finally {
      this._e.ghostty_formatter_free(fmt);
    }
  }

  /**
   * Serialize terminal screen + scrollback as CRLF plain text (fallback when a
   * consumer only accepts a text string).
   */
  serializeScreenText() {
    const raw = this.formatPlainText({ trim: true, unwrap: true, format: C.FMT_FORMAT_PLAIN });
    if (!raw) return "";
    return raw.replace(/\r?\n/g, "\r\n");
  }

  _writeViewportPoint(ptr, col, row) {
    this._u8().fill(0, ptr, ptr + C.SIZEOF_POINT);
    const dv = this._dv();
    dv.setInt32(ptr, C.POINT_TAG_VIEWPORT, true);
    dv.setUint16(ptr + 8, Math.max(0, Math.min(this._cols - 1, Math.floor(col))), true);
    dv.setUint32(ptr + 12, Math.max(0, Math.min(this._rows - 1, Math.floor(row))), true);
  }

  /**
   * Set viewport cell selection `[startCol, startRow]` -> `[endCol, endRow]`.
   */
  setSelection(startCol, startRow, endCol, endRow, rectangle = false) {
    if (this._disposed) return false;
    this._writeViewportPoint(this._s.pointA, startCol, startRow);
    this._writeViewportPoint(this._s.pointB, endCol, endRow);
    this._u8().fill(0, this._s.selection, this._s.selection + C.SIZEOF_SELECTION);
    const rc1 = this._e.ghostty_terminal_grid_ref(this._term, this._s.pointA, this._s.selection);
    const rc2 = this._e.ghostty_terminal_grid_ref(this._term, this._s.pointB, this._s.selection + 8);
    if (rc1 !== C.RESULT_SUCCESS || rc2 !== C.RESULT_SUCCESS) {
      return false;
    }
    this._u8()[this._s.selection + 16] = rectangle ? 1 : 0;
    const rc3 = this._e.ghostty_terminal_set(this._term, C.TERM_OPT_SELECTION, this._s.selection);
    if (rc3 !== C.RESULT_SUCCESS) return false;
    this._hasSelection = true;
    this._selectionValid = true;
    return true;
  }

  selectWordAt(col, row) {
    if (this._disposed) return false;
    this._writeViewportPoint(this._s.pointA, col, row);
    this._u8().fill(0, this._s.selectOpts, this._s.selectOpts + C.SIZEOF_SELECT_WORD_OPTS);
    this._dv().setUint32(this._s.selectOpts, C.SIZEOF_SELECT_WORD_OPTS, true);
    const rcRef = this._e.ghostty_terminal_grid_ref(this._term, this._s.pointA, this._s.selectOpts + 4);
    if (rcRef !== C.RESULT_SUCCESS) return false;
    const rc = this._e.ghostty_terminal_select_word(this._term, this._s.selectOpts, this._s.selection);
    if (rc !== C.RESULT_SUCCESS) return false;
    this._e.ghostty_terminal_set(this._term, C.TERM_OPT_SELECTION, this._s.selection);
    this._hasSelection = true;
    this._selectionValid = true;
    return true;
  }

  selectLineAt(col, row) {
    if (this._disposed) return false;
    this._writeViewportPoint(this._s.pointA, col, row);
    this._u8().fill(0, this._s.selectOpts, this._s.selectOpts + C.SIZEOF_SELECT_LINE_OPTS);
    this._dv().setUint32(this._s.selectOpts, C.SIZEOF_SELECT_LINE_OPTS, true);
    const rcRef = this._e.ghostty_terminal_grid_ref(this._term, this._s.pointA, this._s.selectOpts + 4);
    if (rcRef !== C.RESULT_SUCCESS) return false;
    const rc = this._e.ghostty_terminal_select_line(this._term, this._s.selectOpts, this._s.selection);
    if (rc !== C.RESULT_SUCCESS) return false;
    this._e.ghostty_terminal_set(this._term, C.TERM_OPT_SELECTION, this._s.selection);
    this._hasSelection = true;
    this._selectionValid = true;
    return true;
  }

  selectAll() {
    if (this._disposed) return false;
    const rc = this._e.ghostty_terminal_select_all(this._term, this._s.selection);
    if (rc !== C.RESULT_SUCCESS) return false;
    this._e.ghostty_terminal_set(this._term, C.TERM_OPT_SELECTION, this._s.selection);
    this._hasSelection = true;
    this._selectionValid = true;
    return true;
  }

  clearSelection() {
    if (this._disposed) return;
    if (!this._hasSelection) return;
    this._e.ghostty_terminal_set(this._term, C.TERM_OPT_SELECTION, 0);
    this._hasSelection = false;
    this._selectionValid = false;
  }

  hasSelection() {
    return this._hasSelection && this._selectionValid;
  }

  getSelectionText() {
    if (!this.hasSelection()) return "";
    return this.formatPlainText({ trim: true, unwrap: true, selectionOnly: true });
  }

  /**
   * Encode a key event into a terminal escape/UTF-8 sequence synced with the
   * terminal's current modes (DECCKM, Kitty keyboard, modifyOtherKeys, etc.).
   *
   * @param {{
   *   action?: number,
   *   key: number,
   *   mods?: number,
   *   consumedMods?: number,
   *   utf8?: string,
   *   unshiftedCodepoint?: number,
   *   composing?: boolean,
   * }} ev
   * @returns {string}
   */
  encodeKeyEvent(ev) {
    if (this._disposed) return "";
    this._e.ghostty_key_encoder_set_from_terminal(this._keyEncoder, this._term);
    this._e.ghostty_key_event_set_action(this._keyEvent, ev.action ?? C.KEY_ACTION_PRESS);
    this._e.ghostty_key_event_set_key(this._keyEvent, ev.key || 0);
    this._e.ghostty_key_event_set_mods(this._keyEvent, (ev.mods || 0) & 0xffff);
    this._e.ghostty_key_event_set_consumed_mods(this._keyEvent, (ev.consumedMods || 0) & 0xffff);
    this._e.ghostty_key_event_set_composing(this._keyEvent, ev.composing ? 1 : 0);
    this._e.ghostty_key_event_set_unshifted_codepoint(this._keyEvent, ev.unshiftedCodepoint || 0);

    const utf8Str = typeof ev.utf8 === "string" ? ev.utf8 : "";
    if (utf8Str.length > 0) {
      const encoded = textEncoder.encode(utf8Str);
      const copyLen = Math.min(encoded.byteLength, 64);
      this._u8().set(encoded.subarray(0, copyLen), this._s.keyUtf8);
      this._dv().setUint32(this._s.keyStr, this._s.keyUtf8, true);
      this._dv().setUint32(this._s.keyStr + 4, copyLen, true);
    } else {
      this._dv().setUint32(this._s.keyStr, 0, true);
      this._dv().setUint32(this._s.keyStr + 4, 0, true);
    }
    this._e.ghostty_key_event_set_utf8(this._keyEvent, this._s.keyStr);

    this._dv().setUint32(this._s.u32A, 0, true);
    const rc = this._e.ghostty_key_encoder_encode(
      this._keyEncoder,
      this._keyEvent,
      this._s.keyOut,
      128,
      this._s.u32A,
    );
    if (rc !== C.RESULT_SUCCESS) return "";
    const written = this._dv().getUint32(this._s.u32A, true);
    if (written === 0) return "";
    return textDecoder.decode(this._u8().subarray(this._s.keyOut, this._s.keyOut + written));
  }

  /**
   * Encode pasted text safely using `ghostty_paste_encode`, honoring DEC mode
   * 2004 (bracketed paste) automatically.
   *
   * @param {string} text
   * @returns {string}
   */
  encodePaste(text) {
    if (this._disposed || typeof text !== "string" || text.length === 0) return "";
    const bracketed = this.getMode(C.MODE_BRACKETED_PASTE) ? 1 : 0;
    const raw = textEncoder.encode(text);
    const inPtr = this._e.ghostty_wasm_alloc(raw.byteLength);
    if (!inPtr) return text;
    const outCap = raw.byteLength + 64;
    const outPtr = this._e.ghostty_wasm_alloc(outCap);
    if (!outPtr) {
      this._e.ghostty_wasm_free(inPtr, raw.byteLength);
      return text;
    }
    try {
      this._u8().set(raw, inPtr);
      this._dv().setUint32(this._s.u32A, 0, true);
      const rc = this._e.ghostty_paste_encode(
        inPtr,
        raw.byteLength,
        bracketed,
        outPtr,
        outCap,
        this._s.u32A,
      );
      if (rc !== C.RESULT_SUCCESS) return text;
      const written = this._dv().getUint32(this._s.u32A, true);
      return textDecoder.decode(this._u8().subarray(outPtr, outPtr + written));
    } finally {
      this._e.ghostty_wasm_free(inPtr, raw.byteLength);
      this._e.ghostty_wasm_free(outPtr, outCap);
    }
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    if (this._keyEvent) this._e.ghostty_key_event_free(this._keyEvent);
    if (this._keyEncoder) this._e.ghostty_key_encoder_free(this._keyEncoder);
    if (this._rowCells) this._e.ghostty_render_state_row_cells_free(this._rowCells);
    if (this._rowIter) this._e.ghostty_render_state_row_iterator_free(this._rowIter);
    if (this._rs) this._e.ghostty_render_state_free(this._rs);
    if (this._term) this._e.ghostty_terminal_free(this._term);
    for (const [ptr, len] of this._scratchSizes) {
      this._e.ghostty_wasm_free(ptr, len);
    }
    if (this._slot) this._e.ghostty_wasm_free_opaque(this._slot);
    this._scratchSizes = [];
    this._memBuf = null;
    this._u8View = null;
    this._dvView = null;
  }
}

/**
 * Browser Canvas2D + DOM terminal built directly on `GhosttyVtEngine`.
 * Provides crisp HiDPI rendering, native dirty-row repaints, binary terminal
 * snapshots, mouse selection, clipboard copy/paste, wheel scrollback, IME input,
 * and idle-safe coalesced RAF + visibility-aware cursor blinking.
 */
export class GhosttyTerminal {
  /**
   * @param {WebAssembly.Module} wasmModule
   * @param {{
   *   cols?: number,
   *   rows?: number,
   *   fontSize?: number,
   *   fontFamily?: string,
   *   scrollback?: number,
   *   cursorBlink?: boolean,
   *   cursorStyle?: "block" | "bar" | "underline",
   *   blinkMs?: number,
   *   theme?: Record<string, string>,
   * }} [options]
   */
  constructor(wasmModule, options = {}) {
    this._engine = new GhosttyVtEngine(wasmModule, options);
    this.options = {
      fontSize: Number(options.fontSize) || 13.5,
      fontFamily: options.fontFamily || 'ui-monospace, "SF Mono", Menlo, Consolas, monospace',
      cursorBlink: options.cursorBlink !== false,
      cursorStyle: options.cursorStyle || "block",
      blinkMs: Number(options.blinkMs) || 530,
      theme: options.theme ? { ...options.theme } : {},
    };

    this._hostEl = null;
    this._canvas = null;
    this._ctx = null;
    this._textarea = null;
    this._dpr = 1;
    this._renderScale = 1;
    this._minCols = Math.max(0, Math.floor(Number(options.minCols) || 0));
    this._queryTail = "";
    this._cellW = 8;
    this._cellH = 17;
    this._baselineOffset = 13;
    this._cursorTopOffset = 2;
    this._cursorHeight = 14;
    this._fontCache = new Map();

    this._dataListeners = new Set();
    this._resizeListeners = new Set();
    this._domCleanup = [];

    this._isOpen = false;
    this._focused = false;
    this._hidden = typeof document !== "undefined" && document.visibilityState === "hidden";
    this._cursorBlinkOn = true;
    this._blinkTimer = null;
    this._rafId = null;
    this._pendingForceAll = true;
    this._dirtyWhileHidden = false;
    this._extraDirtyRows = new Set();
    this._prevCursorY = -1;
    this._prevCursorX = -1;
    this._prevCursorVisible = false;
    this._prevScrollbarOffset = -1;

    this._dragging = false;
    this._dragStart = null;
    this._clickCount = 0;
    this._lastClickAt = 0;
    this._lastClickCell = null;
    this._composing = false;
    this._wheelRemainder = 0;
    this._touchActive = false;
    this._touchMoved = false;
    this._touchStartX = 0;
    this._touchStartY = 0;
    this._touchLastY = 0;
    this._touchRemainder = 0;
    this._lastTouchAt = 0;

    this._selectionBg = this.options.theme.selectionBackground || "#3b3014";
    this._selectionFg = this.options.theme.selectionForeground || "#f4f2ee";
    this._cursorAccent = this.options.theme.cursorAccent || "#090909";
  }

  get cols() {
    return this._engine.cols;
  }

  get rows() {
    return this._engine.rows;
  }

  get vtVersion() {
    return this._engine.version;
  }

  get isOpen() {
    return this._isOpen;
  }

  get isDisposed() {
    return this._engine.disposed;
  }

  getMetrics() {
    return { width: this._cellW, height: this._cellH };
  }

  onData(listener) {
    if (typeof listener !== "function") return { dispose() {} };
    this._dataListeners.add(listener);
    return {
      dispose: () => this._dataListeners.delete(listener),
    };
  }

  onResize(listener) {
    if (typeof listener !== "function") return { dispose() {} };
    this._resizeListeners.add(listener);
    return {
      dispose: () => this._resizeListeners.delete(listener),
    };
  }

  _emitData(str) {
    if (!str) return;
    for (const fn of this._dataListeners) {
      try {
        fn(str);
      } catch {
        // Isolate listener errors.
      }
    }
  }

  _emitResize(cols, rows) {
    for (const fn of this._resizeListeners) {
      try {
        fn({ cols, rows });
      } catch {
        // Isolate listener errors.
      }
    }
  }

  _fontString(bold, italic) {
    const key = (bold ? 1 : 0) | (italic ? 2 : 0);
    let cached = this._fontCache.get(key);
    if (!cached) {
      const style = italic ? "italic " : "";
      const weight = bold ? "700 " : "400 ";
      cached = `${style}${weight}${this.options.fontSize}px ${this.options.fontFamily}`;
      this._fontCache.set(key, cached);
    }
    return cached;
  }

  _measureMetrics() {
    if (!this._ctx) return;
    this._fontCache.clear();
    const fs = this.options.fontSize;
    this._ctx.font = this._fontString(false, false);
    this._ctx.textBaseline = "alphabetic";
    const m = this._ctx.measureText("M");
    const width = m.width > 0 ? m.width : fs * 0.6;
    const capAscent =
      typeof m.actualBoundingBoxAscent === "number" && m.actualBoundingBoxAscent > 0
        ? m.actualBoundingBoxAscent
        : fs * 0.72;
    const fontAscent =
      typeof m.fontBoundingBoxAscent === "number" && m.fontBoundingBoxAscent > 0
        ? m.fontBoundingBoxAscent
        : Math.max(capAscent, fs * 0.85);
    const fontDescent =
      typeof m.fontBoundingBoxDescent === "number" && m.fontBoundingBoxDescent > 0
        ? m.fontBoundingBoxDescent
        : fs * 0.25;
    const fontH = fontAscent + fontDescent;
    this._cellW = Math.max(4, Math.ceil(width));
    this._cellH = Math.max(8, Math.ceil(fontH) + 2);
    // Vertically center the font em-box inside cellH so ascenders and descenders align cleanly.
    this._baselineOffset = Math.round((this._cellH - fontH) / 2 + fontAscent);
    // Match cursor height symmetrically to the visual glyph height (~capAscent + descender padding)
    // so the cursor never overhangs far below/above the text line or collides with adjacent rows.
    const curTop = Math.max(1, Math.floor(this._baselineOffset - capAscent - 2));
    const curBottom = Math.min(this._cellH - 1, Math.ceil(this._baselineOffset + Math.min(fontDescent, 2.5)));
    this._cursorTopOffset = curTop;
    this._cursorHeight = Math.max(4, curBottom - curTop);
  }

  _syncCanvasSize() {
    if (!this._canvas || !this._ctx) return;
    const dpr = Math.max(1, Math.min(4, window.devicePixelRatio || 1));
    this._dpr = dpr;
    const scale = this._renderScale > 0 && this._renderScale <= 1 ? this._renderScale : 1;
    const logicalW = Math.max(1, this._engine.cols * this._cellW);
    const logicalH = Math.max(1, this._engine.rows * this._cellH);
    const cssW = Math.max(1, Math.floor(logicalW * scale));
    const cssH = Math.max(1, Math.floor(logicalH * scale));
    const physW = Math.round(cssW * dpr);
    const physH = Math.round(cssH * dpr);
    if (this._canvas.width !== physW || this._canvas.height !== physH) {
      this._canvas.width = physW;
      this._canvas.height = physH;
    }
    this._canvas.style.width = `${cssW}px`;
    this._canvas.style.height = `${cssH}px`;
    this._ctx.setTransform(dpr * scale, 0, 0, dpr * scale, 0, 0);
    this._ctx.textBaseline = "alphabetic";
  }

  open(hostEl) {
    if (!hostEl || this._engine.disposed) return;
    this._hostEl = hostEl;
    hostEl.replaceChildren();
    hostEl.dataset.vtEngine = "libghostty-vt";
    hostEl.dataset.vtVersion = this._engine.version;

    const canvas = document.createElement("canvas");
    canvas.setAttribute("aria-label", "Terminal display");
    canvas.style.touchAction = "pan-y";
    this._canvas = canvas;
    this._ctx = canvas.getContext("2d", { alpha: false });

    const ta = document.createElement("textarea");
    ta.setAttribute("aria-label", "Terminal input");
    ta.setAttribute("autocomplete", "off");
    ta.setAttribute("autocorrect", "off");
    ta.setAttribute("autocapitalize", "off");
    ta.setAttribute("spellcheck", "false");
    ta.style.position = "absolute";
    ta.style.left = "0";
    ta.style.top = "0";
    ta.style.width = "1px";
    ta.style.height = "1px";
    ta.style.fontSize = "16px";
    ta.style.padding = "0";
    ta.style.border = "0";
    ta.style.resize = "none";
    ta.style.overflow = "hidden";
    this._textarea = ta;

    hostEl.appendChild(canvas);
    hostEl.appendChild(ta);

    this._measureMetrics();
    this._syncCanvasSize();
    this._bindDomEvents();
    this._isOpen = true;
    this._startBlink();
    this._scheduleRender(true);
  }

  setFontSize(size) {
    const next = Number(size);
    if (!Number.isFinite(next) || next <= 0 || next === this.options.fontSize) return;
    this.options.fontSize = next;
    this._measureMetrics();
    this._syncCanvasSize();
    this._scheduleRender(true);
  }

  setMinCols(minCols) {
    const next = Math.max(0, Math.floor(Number(minCols) || 0));
    if (next === this._minCols) return;
    this._minCols = next;
    this.fit();
  }

  get renderScale() {
    return this._renderScale;
  }

  fit() {
    if (!this._hostEl || !this._isOpen || this._engine.disposed) return;
    const style = window.getComputedStyle(this._hostEl);
    const padLeft = Number.parseFloat(style.paddingLeft) || 0;
    const padRight = Number.parseFloat(style.paddingRight) || 0;
    const padTop = Number.parseFloat(style.paddingTop) || 0;
    const padBottom = Number.parseFloat(style.paddingBottom) || 0;
    const availW = this._hostEl.clientWidth - padLeft - padRight;
    const availH = this._hostEl.clientHeight - padTop - padBottom;
    if (availW <= 0 || availH <= 0 || this._cellW <= 0 || this._cellH <= 0) return;

    const naturalCols = Math.max(20, Math.floor(availW / this._cellW));
    let cols = naturalCols;
    let scale = 1;
    if (this._minCols > 0 && naturalCols < this._minCols) {
      cols = this._minCols;
      scale = Math.max(0.25, Math.min(1, availW / (cols * this._cellW)));
    }
    const rows = Math.max(8, Math.floor(availH / (this._cellH * scale)));
    const scaleChanged = Math.abs(scale - this._renderScale) > 1e-4;
    this._renderScale = scale;
    if (cols !== this._engine.cols || rows !== this._engine.rows) {
      this.resize(cols, rows);
    } else {
      // Ensure canvas DPR and scale stay crisp on display/zoom change.
      const dpr = Math.max(1, Math.min(4, window.devicePixelRatio || 1));
      if (dpr !== this._dpr || scaleChanged) {
        this._syncCanvasSize();
        this._scheduleRender(true);
      }
    }
  }

  resize(cols, rows) {
    if (this._engine.disposed) return;
    const prevC = this._engine.cols;
    const prevR = this._engine.rows;
    this._engine.resize(cols, rows);
    if (this._engine.cols !== prevC || this._engine.rows !== prevR) {
      this._syncCanvasSize();
      this._scheduleRender(true);
      this._emitResize(this._engine.cols, this._engine.rows);
    }
  }

  _handleVtQueries(data) {
    let text = "";
    if (typeof data === "string") {
      text = data;
    } else if (data instanceof Uint8Array && data.byteLength > 0) {
      // Fast ASCII scan for ESC (0x1b) before decoding.
      if (data.indexOf(0x1b) < 0 && !this._queryTail) return;
      text = new TextDecoder("latin1").decode(data);
    } else {
      return;
    }
    if (!this._queryTail && text.indexOf("\x1b") < 0) return;

    const combined = this._queryTail + text;
    // Match standard VT100/xterm terminal size and cursor position queries.
    // ESC [ 18 t -> report text area size in chars (ESC [ 8 ; rows ; cols t)
    // ESC [ 6 n  -> cursor position report (ESC [ row ; col R)
    const re = /\x1b\[(18t|6n)/g;
    let m;
    while ((m = re.exec(combined)) !== null) {
      if (m[1] === "18t") {
        this._emitData(`\x1b[8;${this._engine.rows};${this._engine.cols}t`);
      } else if (m[1] === "6n") {
        const st = this._engine.updateRenderState();
        const curRow = Math.max(1, Math.min(this._engine.rows, (st.cursor?.y ?? 0) + 1));
        const curCol = Math.max(1, Math.min(this._engine.cols, (st.cursor?.x ?? 0) + 1));
        this._emitData(`\x1b[${curRow};${curCol}R`);
      }
    }
    // Preserve trailing partial ESC sequence (up to 4 bytes) across split UART chunks.
    const lastEsc = combined.lastIndexOf("\x1b");
    if (lastEsc >= 0 && combined.length - lastEsc <= 4) {
      const tail = combined.slice(lastEsc);
      this._queryTail = tail === "\x1b" || /^\x1b\[[0-9]{0,2}$/.test(tail) ? tail : "";
    } else {
      this._queryTail = "";
    }
  }

  write(data) {
    if (this._engine.disposed) return;
    this._engine.write(data);
    this._handleVtQueries(data);
    this._resetBlinkSolid();
    this._scheduleRender(false);
  }

  writeln(data = "") {
    if (this._engine.disposed) return;
    this._engine.writeln(data);
    this._resetBlinkSolid();
    this._scheduleRender(false);
  }

  clear() {
    if (this._engine.disposed) return;
    this._engine.clear();
    this._resetBlinkSolid();
    this._scheduleRender(true);
  }

  reset() {
    if (this._engine.disposed) return;
    this._engine.reset();
    this._resetBlinkSolid();
    this._scheduleRender(true);
  }

  scrollToBottom() {
    if (this._engine.disposed) return;
    this._engine.scrollToBottom();
    this._scheduleRender(true);
  }

  focus() {
    if (this._engine.disposed || !this._textarea) return;
    try {
      this._textarea.focus({ preventScroll: true });
    } catch {
      this._textarea.focus();
    }
  }

  blur() {
    if (this._textarea) this._textarea.blur();
  }

  hasSelection() {
    return this._engine.hasSelection();
  }

  getSelection() {
    return this._engine.getSelectionText();
  }

  selectAll() {
    if (this._engine.selectAll()) {
      this._scheduleRender(true);
    }
  }

  clearSelection() {
    if (this._engine.hasSelection()) {
      this._engine.clearSelection();
      this._scheduleRender(true);
    }
  }

  /**
   * Capture a full binary `libghostty-vt` terminal state snapshot (`GHOSTSNP`).
   *
   * @returns {Uint8Array | null}
   */
  captureVtSnapshot() {
    if (this._engine.disposed) return null;
    try {
      return this._engine.exportSnapshot();
    } catch {
      return null;
    }
  }

  /**
   * Restore a binary `libghostty-vt` terminal state snapshot (`GHOSTSNP`) and
   * repaint the full viewport immediately on the next frame.
   *
   * @param {Uint8Array | null | undefined} bytes
   * @returns {boolean}
   */
  restoreVtSnapshot(bytes) {
    if (this._engine.disposed || !isGhosttySnapshotBytes(bytes)) return false;
    try {
      this._engine.restoreSnapshot(bytes);
      this._prevCursorY = -1;
      this._prevCursorX = -1;
      this._prevScrollbarOffset = -1;
      this._resetBlinkSolid();
      this._scheduleRender(true);
      return true;
    } catch {
      return false;
    }
  }

  /**
   * Plain-text serialization via `ghostty_formatter_*` for fallback paths.
   */
  serializeScreen() {
    if (this._engine.disposed) return "";
    try {
      return this._engine.serializeScreenText();
    } catch {
      return "";
    }
  }

  setHidden(nextHidden) {
    const next = Boolean(nextHidden);
    if (next === this._hidden) return;
    this._hidden = next;
    if (next) {
      this._stopBlink();
      if (this._rafId !== null) {
        cancelAnimationFrame(this._rafId);
        this._rafId = null;
      }
      this._cursorBlinkOn = true;
    } else {
      this._resetBlinkSolid();
      const force = this._dirtyWhileHidden || this._pendingForceAll;
      this._dirtyWhileHidden = false;
      this._scheduleRender(force || true);
    }
  }

  _stopBlink() {
    if (this._blinkTimer !== null) {
      clearInterval(this._blinkTimer);
      this._blinkTimer = null;
    }
  }

  _startBlink() {
    this._stopBlink();
    if (this._engine.disposed || this._hidden || !this.options.cursorBlink) return;
    this._blinkTimer = window.setInterval(() => {
      if (this._engine.disposed || this._hidden || !this._isOpen) return;
      this._cursorBlinkOn = !this._cursorBlinkOn;
      if (this._prevCursorY >= 0) {
        this._extraDirtyRows.add(this._prevCursorY);
      }
      this._scheduleRender(false);
    }, this.options.blinkMs);
  }

  _resetBlinkSolid() {
    this._cursorBlinkOn = true;
    if (this._prevCursorY >= 0) {
      this._extraDirtyRows.add(this._prevCursorY);
    }
    this._startBlink();
  }

  _scheduleRender(forceAll = false) {
    if (this._engine.disposed || !this._isOpen) return;
    if (forceAll) this._pendingForceAll = true;
    if (this._hidden) {
      this._dirtyWhileHidden = true;
      return;
    }
    if (this._rafId === null) {
      this._rafId = requestAnimationFrame(() => this._renderFrame());
    }
  }

  _renderFrame() {
    this._rafId = null;
    if (this._engine.disposed || this._hidden || !this._isOpen || !this._ctx) return;

    const forceAll = this._pendingForceAll;
    this._pendingForceAll = false;

    const state = this._engine.updateRenderState();
    const sb = this._engine.getScrollbar();
    const scrollbarMoved = sb.offset !== this._prevScrollbarOffset;
    this._prevScrollbarOffset = sb.offset;

    const cursor = state.cursor;
    const cursorMoved =
      cursor.viewportHasValue &&
      (cursor.x !== this._prevCursorX ||
        cursor.y !== this._prevCursorY ||
        cursor.visible !== this._prevCursorVisible);

    const extraRows = new Set(this._extraDirtyRows);
    this._extraDirtyRows.clear();
    if (cursorMoved) {
      if (this._prevCursorY >= 0) extraRows.add(this._prevCursorY);
      if (cursor.viewportHasValue) extraRows.add(cursor.y);
    }

    const fullRepaint =
      forceAll ||
      state.dirty === C.RS_DIRTY_FULL ||
      scrollbarMoved;

    if (!fullRepaint && state.dirty === C.RS_DIRTY_FALSE && extraRows.size === 0) {
      this._engine.cleanRenderState();
      return;
    }

    const ctx = this._ctx;
    const cellW = this._cellW;
    const cellH = this._cellH;
    const totalW = state.cols * cellW;
    const totalH = state.rows * cellH;

    if (fullRepaint) {
      ctx.fillStyle = this._engine.defaultBgCss;
      ctx.fillRect(0, 0, totalW, totalH);
    }

    const styleCache = new Map();
    this._engine.forEachRenderRow(
      { dirtyOnly: !fullRepaint, extraRows: fullRepaint ? null : extraRows },
      (y) => {
        styleCache.clear();
        this._paintRow(y, state.cols, fullRepaint, cursor, styleCache);
      },
    );

    // Draw subtle internal scrollbar thumb when scrolled up in scrollback.
    if (sb.total > sb.len && sb.len > 0 && sb.offset < sb.total - sb.len) {
      const barW = 4;
      const trackH = totalH - 4;
      const thumbH = Math.max(18, Math.round((sb.len / sb.total) * trackH));
      const maxOffset = Math.max(1, sb.total - sb.len);
      const thumbY = 2 + Math.round((sb.offset / maxOffset) * Math.max(0, trackH - thumbH));
      ctx.fillStyle = "rgba(244, 242, 238, 0.28)";
      ctx.fillRect(totalW - barW - 2, thumbY, barW, thumbH);
    }

    this._prevCursorX = cursor.viewportHasValue ? cursor.x : -1;
    this._prevCursorY = cursor.viewportHasValue ? cursor.y : -1;
    this._prevCursorVisible = cursor.visible;
    this._engine.cleanRenderState();
  }

  _paintRow(y, cols, alreadyCleared, cursor, styleCache) {
    const ctx = this._ctx;
    const cellW = this._cellW;
    const cellH = this._cellH;
    const rowY = y * cellH;
    const baselineY = rowY + this._baselineOffset;
    const defaultBg = this._engine.defaultBgCss;
    const defaultFg = this._engine.defaultFgCss;

    if (!alreadyCleared) {
      ctx.fillStyle = defaultBg;
      ctx.fillRect(0, rowY, cols * cellW, cellH);
    }

    const { cellsPtr, cellsLen, selStart, selEnd } = this._engine.readCurrentRow();
    const colCount = Math.min(cols, cellsLen);
    if (!cellsPtr || colCount <= 0) return;

    const palette = this._engine.paletteCss;
    const drawCursorRow =
      cursor.viewportHasValue &&
      cursor.visible &&
      cursor.y === y &&
      (!cursor.blinking || this._cursorBlinkOn || !this._focused);

    let lastFont = "";
    let lastFill = "";
    let lastAlpha = 1;

    for (let x = 0; x < colCount; x++) {
      // Re-fetch DataView on every cell in case a style/grapheme Wasm call grew memory.
      const dv = this._engine._dv();
      const off = cellsPtr + x * 8;
      const lo = dv.getUint32(off, true);
      const hi = dv.getUint32(off + 4, true);

      const wide = (hi >>> 10) & 3;
      if (wide === C.CELL_WIDE_SPACER_TAIL) continue;

      const contentTag = lo & 3;
      const styleId = ((lo >>> 26) | ((hi & 0x3ff) << 6)) & 0xffff;
      const span = wide === C.CELL_WIDE_WIDE ? 2 : 1;
      const cellX = x * cellW;
      const drawW = span * cellW;

      let style = null;
      if (styleId !== 0) {
        style = styleCache.get(styleId);
        if (!style) {
          style = this._engine.readCurrentRowCellStyle(x);
          styleCache.set(styleId, style);
        }
      }

      let fg = style?.fgCss || defaultFg;
      let bg = style?.bgCss || null;
      const flags = style ? style.flags : 0;

      if (contentTag === C.CELL_CONTENT_BG_PALETTE) {
        bg = palette[(lo >>> 2) & 0xff];
      } else if (contentTag === C.CELL_CONTENT_BG_RGB) {
        bg = rgbCss((lo >>> 2) & 0xff, (lo >>> 10) & 0xff, (lo >>> 18) & 0xff);
      }

      if ((flags & C.STYLE_FLAG_INVERSE) !== 0) {
        const tmpFg = fg;
        fg = bg || defaultBg;
        bg = tmpFg;
      }

      const isSelected = selStart >= 0 && x >= selStart && x <= selEnd;
      if (isSelected) {
        bg = this._selectionBg;
        fg = this._selectionFg;
      }

      const isCursorCell = drawCursorRow && x === cursor.x;
      if (bg && bg !== defaultBg) {
        if (lastAlpha !== 1) {
          ctx.globalAlpha = 1;
          lastAlpha = 1;
        }
        if (lastFill !== bg) {
          ctx.fillStyle = bg;
          lastFill = bg;
        }
        ctx.fillRect(cellX, rowY, drawW, cellH);
      }

      if (isCursorCell && this._focused && cursor.style === C.CURSOR_STYLE_BLOCK) {
        if (lastAlpha !== 1) {
          ctx.globalAlpha = 1;
          lastAlpha = 1;
        }
        ctx.fillStyle = this._engine.cursorCss;
        lastFill = this._engine.cursorCss;
        ctx.fillRect(cellX, rowY + this._cursorTopOffset, drawW, this._cursorHeight);
        fg = this._cursorAccent;
      }

      // Extract glyph text if visible
      let glyph = "";
      if ((flags & C.STYLE_FLAG_INVISIBLE) === 0) {
        if (contentTag === C.CELL_CONTENT_CODEPOINT) {
          const cp = (lo >>> 2) & 0x1fffff;
          if (cp > 0x20) {
            glyph = String.fromCodePoint(cp);
          }
        } else if (contentTag === C.CELL_CONTENT_GRAPHEME) {
          glyph = this._engine.readCurrentRowCellGrapheme(x);
        }
      }

      if (glyph) {
        const font = this._fontString(
          (flags & C.STYLE_FLAG_BOLD) !== 0,
          (flags & C.STYLE_FLAG_ITALIC) !== 0,
        );
        if (font !== lastFont) {
          ctx.font = font;
          lastFont = font;
        }
        const alpha = (flags & C.STYLE_FLAG_FAINT) !== 0 ? 0.55 : 1;
        if (alpha !== lastAlpha) {
          ctx.globalAlpha = alpha;
          lastAlpha = alpha;
        }
        if (lastFill !== fg) {
          ctx.fillStyle = fg;
          lastFill = fg;
        }
        ctx.fillText(glyph, cellX, baselineY);
      }

      // Text decorations (underline, strikethrough, overline)
      const ul = style ? style.underline : 0;
      if (ul !== C.UNDERLINE_NONE || (flags & (C.STYLE_FLAG_STRIKETHROUGH | C.STYLE_FLAG_OVERLINE)) !== 0) {
        if (lastAlpha !== 1) {
          ctx.globalAlpha = 1;
          lastAlpha = 1;
        }
        if (ul !== C.UNDERLINE_NONE) {
          const ulColor = style.ulCss || fg;
          ctx.fillStyle = ulColor;
          lastFill = ulColor;
          const ulY = Math.min(rowY + cellH - 1, baselineY + 2);
          if (ul === C.UNDERLINE_DOUBLE) {
            ctx.fillRect(cellX, ulY - 1, drawW, 1);
            ctx.fillRect(cellX, ulY + 1, drawW, 1);
          } else if (ul === C.UNDERLINE_CURLY) {
            ctx.strokeStyle = ulColor;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(cellX, ulY);
            ctx.quadraticCurveTo(cellX + drawW * 0.25, ulY - 1.5, cellX + drawW * 0.5, ulY);
            ctx.quadraticCurveTo(cellX + drawW * 0.75, ulY + 1.5, cellX + drawW, ulY);
            ctx.stroke();
          } else if (ul === C.UNDERLINE_DOTTED) {
            for (let dx = 0; dx < drawW; dx += 2) {
              ctx.fillRect(cellX + dx, ulY, 1, 1);
            }
          } else if (ul === C.UNDERLINE_DASHED) {
            for (let dx = 0; dx < drawW; dx += 4) {
              ctx.fillRect(cellX + dx, ulY, Math.min(2, drawW - dx), 1);
            }
          } else {
            ctx.fillRect(cellX, ulY, drawW, 1);
          }
        }
        if ((flags & C.STYLE_FLAG_STRIKETHROUGH) !== 0) {
          if (lastFill !== fg) {
            ctx.fillStyle = fg;
            lastFill = fg;
          }
          ctx.fillRect(cellX, rowY + Math.round(cellH * 0.5), drawW, 1);
        }
        if ((flags & C.STYLE_FLAG_OVERLINE) !== 0) {
          if (lastFill !== fg) {
            ctx.fillStyle = fg;
            lastFill = fg;
          }
          ctx.fillRect(cellX, rowY + 1, drawW, 1);
        }
      }

      // Non-block or unfocused hollow cursor overlays
      if (isCursorCell) {
        if (lastAlpha !== 1) {
          ctx.globalAlpha = 1;
          lastAlpha = 1;
        }
        const curY = rowY + this._cursorTopOffset;
        const curH = this._cursorHeight;
        if (!this._focused || cursor.style === C.CURSOR_STYLE_BLOCK_HOLLOW) {
          ctx.strokeStyle = this._engine.cursorCss;
          ctx.lineWidth = 1;
          ctx.strokeRect(cellX + 0.5, curY + 0.5, drawW - 1, curH - 1);
        } else if (cursor.style === C.CURSOR_STYLE_BAR) {
          ctx.fillStyle = this._engine.cursorCss;
          lastFill = this._engine.cursorCss;
          ctx.fillRect(cellX, curY, 2, curH);
        } else if (cursor.style === C.CURSOR_STYLE_UNDERLINE) {
          ctx.fillStyle = this._engine.cursorCss;
          lastFill = this._engine.cursorCss;
          ctx.fillRect(cellX, curY + curH - 2, drawW, 2);
        }
      }
    }

    if (lastAlpha !== 1) {
      ctx.globalAlpha = 1;
    }
  }

  _clientToCell(clientX, clientY) {
    if (!this._canvas) return { col: 0, row: 0 };
    const rect = this._canvas.getBoundingClientRect();
    const scale = this._renderScale > 0 && this._renderScale <= 1 ? this._renderScale : 1;
    const x = Math.max(0, clientX - rect.left);
    const y = Math.max(0, clientY - rect.top);
    const col = Math.max(0, Math.min(this._engine.cols - 1, Math.floor(x / (this._cellW * scale))));
    const row = Math.max(0, Math.min(this._engine.rows - 1, Math.floor(y / (this._cellH * scale))));
    return { col, row };
  }

  _bindDomEvents() {
    const host = this._hostEl;
    const ta = this._textarea;
    if (!host || !ta) return;

    const add = (target, type, handler, opts) => {
      target.addEventListener(type, handler, opts);
      this._domCleanup.push(() => target.removeEventListener(type, handler, opts));
    };

    const isMac = typeof navigator !== "undefined" && /Mac|iPhone|iPad/i.test(navigator.platform || navigator.userAgent || "");

    const copySelectionToClipboard = () => {
      const text = this.getSelection();
      if (!text) return false;
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        navigator.clipboard.writeText(text).catch(() => {});
      }
      return true;
    };

    add(ta, "focus", () => {
      this._focused = true;
      this._resetBlinkSolid();
      if (this._prevCursorY >= 0) this._extraDirtyRows.add(this._prevCursorY);
      this._scheduleRender(false);
    });

    add(ta, "blur", () => {
      this._focused = false;
      if (this._prevCursorY >= 0) this._extraDirtyRows.add(this._prevCursorY);
      this._scheduleRender(false);
    });

    add(ta, "compositionstart", () => {
      this._composing = true;
    });

    add(ta, "compositionend", (ev) => {
      this._composing = false;
      const data = ev.data || ta.value || "";
      ta.value = "";
      if (data) {
        this._engine.scrollToBottom();
        this._resetBlinkSolid();
        this._emitData(data);
        this._scheduleRender(false);
      }
    });

    add(ta, "input", () => {
      if (this._composing) return;
      const val = ta.value;
      if (!val) return;
      ta.value = "";
      this._engine.scrollToBottom();
      this._resetBlinkSolid();
      this._emitData(val);
      this._scheduleRender(false);
    });

    add(ta, "paste", (ev) => {
      const text = ev.clipboardData?.getData("text/plain") || "";
      if (!text) return;
      ev.preventDefault();
      ta.value = "";
      const encoded = this._engine.encodePaste(text);
      if (encoded) {
        this._engine.scrollToBottom();
        this._resetBlinkSolid();
        this._emitData(encoded);
        this._scheduleRender(false);
      }
    });

    add(host, "copy", (ev) => {
      const text = this.getSelection();
      if (!text) return;
      ev.preventDefault();
      ev.clipboardData?.setData("text/plain", text);
    });

    add(ta, "keydown", (ev) => {
      if (this._composing || ev.isComposing || ev.keyCode === 229) return;
      if (MODIFIER_ONLY_KEYS.has(ev.key)) return;

      const lowerKey = typeof ev.key === "string" ? ev.key.toLowerCase() : "";

      // Preserve browser/DevTools shortcuts.
      if (ev.key === "F12") return;
      if (ev.metaKey && !ev.ctrlKey) {
        if (lowerKey === "c" && this.hasSelection()) {
          ev.preventDefault();
          copySelectionToClipboard();
          return;
        }
        if (lowerKey === "v") {
          // Let native paste event fire on the textarea.
          return;
        }
        if (lowerKey === "a") {
          ev.preventDefault();
          this.selectAll();
          return;
        }
        // Let Cmd+R, Cmd+L, Cmd+T, Cmd+W, Cmd+Option+I, Cmd+Plus/Minus etc. pass through.
        return;
      }

      if (ev.ctrlKey && ev.shiftKey && !ev.altKey && !ev.metaKey) {
        if (lowerKey === "c" && this.hasSelection()) {
          ev.preventDefault();
          copySelectionToClipboard();
          return;
        }
        if (lowerKey === "v") {
          // Let native paste event fire.
          return;
        }
        if (!isMac && lowerKey === "a") {
          ev.preventDefault();
          this.selectAll();
          return;
        }
      }

      // Page scrollback with Shift+PageUp / Shift+PageDown.
      if (ev.shiftKey && !ev.ctrlKey && !ev.altKey && !ev.metaKey) {
        if (ev.key === "PageUp") {
          ev.preventDefault();
          this._engine.scrollLines(-Math.max(1, this._engine.rows - 1));
          this._scheduleRender(true);
          return;
        }
        if (ev.key === "PageDown") {
          ev.preventDefault();
          this._engine.scrollLines(Math.max(1, this._engine.rows - 1));
          this._scheduleRender(true);
          return;
        }
      }

      const keyEnum = mapDomCodeToGhosttyKey(ev.code);
      const mods = buildGhosttyMods(ev);
      const isSingleChar =
        typeof ev.key === "string" &&
        ev.key.length > 0 &&
        Array.from(ev.key).length === 1 &&
        !ev.ctrlKey &&
        !ev.metaKey;
      const utf8 = isSingleChar ? ev.key : "";
      const unshiftedCodepoint = inferUnshiftedCodepoint(ev.code, ev.key);

      const encoded = this._engine.encodeKeyEvent({
        action: ev.repeat ? C.KEY_ACTION_REPEAT : C.KEY_ACTION_PRESS,
        key: keyEnum,
        mods,
        consumedMods: isSingleChar && ev.shiftKey ? C.MOD_SHIFT : 0,
        utf8,
        unshiftedCodepoint,
        composing: false,
      });

      if (encoded) {
        ev.preventDefault();
        ta.value = "";
        if (this.hasSelection()) {
          this._engine.clearSelection();
        }
        this._engine.scrollToBottom();
        this._resetBlinkSolid();
        this._emitData(encoded);
        this._scheduleRender(false);
      }
    });

    add(
      host,
      "touchstart",
      (ev) => {
        if (!ev.touches || ev.touches.length !== 1) {
          this._touchActive = false;
          return;
        }
        const t = ev.touches[0];
        this._touchActive = true;
        this._touchMoved = false;
        this._touchStartX = t.clientX;
        this._touchStartY = t.clientY;
        this._touchLastY = t.clientY;
        this._touchRemainder = 0;
      },
      { passive: true },
    );

    add(
      host,
      "touchmove",
      (ev) => {
        if (!this._touchActive || !ev.touches || ev.touches.length !== 1) return;
        const t = ev.touches[0];
        const dx = t.clientX - this._touchStartX;
        const dyTotal = t.clientY - this._touchStartY;
        if (!this._touchMoved && (Math.abs(dx) > 8 || Math.abs(dyTotal) > 8)) {
          this._touchMoved = true;
        }
        const stepY = this._touchLastY - t.clientY;
        this._touchLastY = t.clientY;
        if (!this._touchMoved || stepY === 0) return;

        const sb = this._engine.getScrollbar();
        const hasScrollback = sb.total > sb.len && sb.len > 0;
        const canScrollUp = sb.offset > 0;
        const canScrollDown = sb.offset < sb.total - sb.len;
        if (hasScrollback && ((stepY < 0 && canScrollUp) || (stepY > 0 && canScrollDown))) {
          ev.preventDefault();
          const effCellH = Math.max(1, this._cellH * (this._renderScale || 1));
          this._touchRemainder += stepY / effCellH;
          const whole = Math.trunc(this._touchRemainder);
          if (whole !== 0) {
            this._touchRemainder -= whole;
            this._engine.scrollLines(whole);
            this._scheduleRender(true);
          }
        }
      },
      { passive: false },
    );

    add(
      host,
      "touchend",
      (ev) => {
        const wasTap = this._touchActive && !this._touchMoved;
        this._touchActive = false;
        this._touchMoved = false;
        this._touchRemainder = 0;
        this._lastTouchAt = performance.now();
        // Focus keyboard only on a clean stationary tap, never after a scroll swipe.
        // preventDefault() suppresses iOS Safari's delayed synthetic mousedown on <canvas>,
        // which would otherwise blur the hidden <textarea> 50ms later and close the keyboard.
        if (wasTap) {
          if (typeof ev?.preventDefault === "function") {
            ev.preventDefault();
          }
          if (document.activeElement !== ta) {
            this.focus();
          }
        }
      },
      { passive: false },
    );

    add(
      host,
      "touchcancel",
      () => {
        this._touchActive = false;
        this._touchMoved = false;
        this._touchRemainder = 0;
        this._lastTouchAt = performance.now();
      },
      { passive: true },
    );

    add(host, "mousedown", (ev) => {
      if (ev.button !== 0) return;
      if (performance.now() - this._lastTouchAt < 550) {
        if (this._focused) {
          ev.preventDefault();
        }
        return;
      }
      // Prevent browser default mousedown on the non-focusable canvas from
      // immediately blurring the hidden input textarea right after focus().
      ev.preventDefault();
      this.focus();
      const cell = this._clientToCell(ev.clientX, ev.clientY);
      const now = performance.now();
      if (
        this._lastClickCell &&
        this._lastClickCell.col === cell.col &&
        this._lastClickCell.row === cell.row &&
        now - this._lastClickAt < 420
      ) {
        this._clickCount = Math.min(3, this._clickCount + 1);
      } else {
        this._clickCount = 1;
      }
      this._lastClickAt = now;
      this._lastClickCell = cell;

      if (this._clickCount === 2) {
        this._dragging = false;
        this._engine.selectWordAt(cell.col, cell.row);
        this._scheduleRender(true);
      } else if (this._clickCount === 3) {
        this._dragging = false;
        this._engine.selectLineAt(cell.col, cell.row);
        this._scheduleRender(true);
      } else {
        this._dragging = true;
        this._dragStart = cell;
        if (this.hasSelection()) {
          this._engine.clearSelection();
          this._scheduleRender(true);
        }
      }
    });

    add(host, "click", () => {
      if (performance.now() - this._lastTouchAt < 550) return;
      if (document.activeElement !== ta) {
        this.focus();
      }
    });

    add(window, "mousemove", (ev) => {
      if (!this._dragging || !this._dragStart) return;
      const cell = this._clientToCell(ev.clientX, ev.clientY);
      if (cell.col === this._dragStart.col && cell.row === this._dragStart.row) {
        if (this.hasSelection()) {
          this._engine.clearSelection();
          this._scheduleRender(true);
        }
        return;
      }
      this._engine.setSelection(this._dragStart.col, this._dragStart.row, cell.col, cell.row);
      this._scheduleRender(true);
    });

    add(window, "mouseup", () => {
      if (!this._dragging) return;
      this._dragging = false;
      this._dragStart = null;
    });

    add(
      host,
      "wheel",
      (ev) => {
        if (ev.ctrlKey) return;
        const deltaLines =
          ev.deltaMode === 1
            ? ev.deltaY
            : ev.deltaMode === 2
              ? ev.deltaY * this._engine.rows
              : ev.deltaY / Math.max(1, this._cellH * 1.5);
        this._wheelRemainder += deltaLines;
        const whole = Math.trunc(this._wheelRemainder);
        if (whole !== 0) {
          this._wheelRemainder -= whole;
          this._engine.scrollLines(whole);
          this._scheduleRender(true);
        }
      },
      { passive: true },
    );
  }

  dispose() {
    this._isOpen = false;
    this._stopBlink();
    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
    for (const fn of this._domCleanup) {
      try {
        fn();
      } catch {
        // Ignore cleanup errors.
      }
    }
    this._domCleanup = [];
    this._dataListeners.clear();
    this._resizeListeners.clear();
    if (this._hostEl) {
      this._hostEl.replaceChildren();
      this._hostEl = null;
    }
    this._canvas = null;
    this._ctx = null;
    this._textarea = null;
    this._engine.dispose();
  }
}
