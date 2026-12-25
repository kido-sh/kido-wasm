import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import {
  GHOSTTY_VT_CONSTANTS as C,
  GhosttyTerminal,
  GhosttyVtEngine,
  buildDefaultPalette256,
  buildGhosttyMods,
  inferUnshiftedCodepoint,
  isGhosttySnapshotBytes,
  mapDomCodeToGhosttyKey,
  parseHexRgb,
} from "../src/ghostty-vt-terminal.js";

const WASM_PATH = path.resolve(
  import.meta.dirname,
  "..",
  "vendor",
  "ghostty-vt",
  "ghostty-vt.wasm",
);

const wasmBytes = fs.readFileSync(WASM_PATH);
const wasmModule = new WebAssembly.Module(wasmBytes);

test("GhosttyVtEngine exposes official libghostty-vt 1.1 version and native dirty tracking", () => {
  const engine = new GhosttyVtEngine(wasmModule, {
    cols: 80,
    rows: 24,
    scrollback: 200,
    theme: {
      background: "#050505",
      foreground: "#f4f2ee",
      cursor: "#f8c446",
      green: "#6ee09c",
    },
  });
  try {
    assert.match(engine.version, /^1\.1\./);
    assert.equal(engine.cols, 80);
    assert.equal(engine.rows, 24);

    engine.write("\x1b[1;38;2;110;224;156mKido\x1b[0m \x1b[48;5;196mVT\x1b[0m 日本語 👩‍💻\r\n# ");

    const st1 = engine.updateRenderState();
    assert.equal(st1.dirty, C.RS_DIRTY_FULL);
    assert.equal(st1.cursor.x, 2);
    assert.equal(st1.cursor.y, 1);
    assert.equal(st1.cursor.visible, true);

    let firstCellStyle = null;
    let sawGrapheme = "";
    engine.forEachRenderRow({ dirtyOnly: false }, (y) => {
      const { cellsPtr, cellsLen } = engine.readCurrentRow();
      assert.equal(cellsLen, 80);
      if (y === 0) {
        firstCellStyle = engine.readCurrentRowCellStyle(0);
        const dv = engine._dv();
        for (let x = 0; x < 30; x++) {
          const lo = dv.getUint32(cellsPtr + x * 8, true);
          if ((lo & 3) === C.CELL_CONTENT_GRAPHEME) {
            sawGrapheme = engine.readCurrentRowCellGrapheme(x);
            break;
          }
        }
      }
    });
    assert.equal(firstCellStyle.fgCss, "rgb(110,224,156)");
    assert.equal((firstCellStyle.flags & C.STYLE_FLAG_BOLD) !== 0, true);
    assert.ok(sawGrapheme.length > 0, "expected UTF-8 grapheme cluster readout");

    engine.cleanRenderState();

    // Unchanged terminal must report DIRTY_FALSE and visit 0 dirty rows.
    const st2 = engine.updateRenderState();
    assert.equal(st2.dirty, C.RS_DIRTY_FALSE);
    const visitedClean = engine.forEachRenderRow({ dirtyOnly: true }, () => {});
    assert.equal(visitedClean, 0);

    // Updating a single row marks PARTIAL and visits only the modified row.
    engine.write("uname");
    const st3 = engine.updateRenderState();
    assert.equal(st3.dirty, C.RS_DIRTY_PARTIAL);
    const dirtyRows = [];
    engine.forEachRenderRow({ dirtyOnly: true }, (y) => dirtyRows.push(y));
    assert.deepEqual(dirtyRows, [1]);
    engine.cleanRenderState();
  } finally {
    engine.dispose();
  }
});

test("GhosttyVtEngine round-trips binary GHOSTSNP terminal snapshots across reflow", () => {
  const src = new GhosttyVtEngine(wasmModule, { cols: 60, rows: 16 });
  const dst = new GhosttyVtEngine(wasmModule, { cols: 80, rows: 24 });
  try {
    src.write("\x1b[38;2;248;196;70mUNIVERSE=A\x1b[0m\r\n");
    for (let i = 1; i <= 25; i++) {
      src.write(`line-${i} ok\r\n`);
    }
    src.write("# prompt-ready");

    const snap = src.exportSnapshot();
    assert.equal(isGhosttySnapshotBytes(snap), true);
    assert.ok(snap.byteLength > 64);

    // Corrupt snapshot must be rejected cleanly without corrupting dst.
    assert.throws(() => dst.restoreSnapshot(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8])));

    const restored = dst.restoreSnapshot(snap);
    assert.deepEqual(restored, { cols: 80, rows: 24 });

    const plain = dst.formatPlainText({ trim: true, unwrap: true });
    assert.ok(plain.includes("UNIVERSE=A"), "scrollback line preserved");
    assert.ok(plain.includes("line-25 ok"), "history lines preserved");
    assert.ok(plain.includes("# prompt-ready"), "active prompt preserved");

    const st = dst.updateRenderState();
    assert.equal(st.cursor.x, "# prompt-ready".length);
    assert.equal(st.cols, 80);
    assert.equal(st.rows, 24);

    // Scroll up to verify scrollback survives binary snapshot restore.
    const sbBottom = dst.getScrollbar();
    assert.ok(sbBottom.total > 24);
    dst.scrollToTop();
    const sbTop = dst.getScrollbar();
    assert.equal(sbTop.offset, 0);
    dst.scrollToBottom();
    assert.equal(dst.getScrollbar().offset, sbBottom.offset);
  } finally {
    src.dispose();
    dst.dispose();
  }
});

test("GhosttyVtEngine encodes keys, DECCKM arrows, selection copy, and bracketed paste", () => {
  const engine = new GhosttyVtEngine(wasmModule, { cols: 80, rows: 24 });
  try {
    engine.write("alpha beta gamma\r\nsecond line");

    // Key encoding: Ctrl+C, Enter, normal ArrowUp, DECCKM ArrowUp
    assert.equal(
      engine.encodeKeyEvent({
        key: mapDomCodeToGhosttyKey("KeyC"),
        mods: C.MOD_CTRL,
        unshiftedCodepoint: inferUnshiftedCodepoint("KeyC", "c"),
      }),
      "\x03",
    );
    assert.equal(
      engine.encodeKeyEvent({
        key: mapDomCodeToGhosttyKey("Enter"),
        mods: 0,
      }),
      "\r",
    );
    assert.equal(
      engine.encodeKeyEvent({
        key: mapDomCodeToGhosttyKey("ArrowUp"),
        mods: 0,
      }),
      "\x1b[A",
    );

    // Enable DECCKM application cursor keys (?1h) -> ArrowUp switches to ESC O A.
    engine.write("\x1b[?1h");
    assert.equal(
      engine.encodeKeyEvent({
        key: mapDomCodeToGhosttyKey("ArrowUp"),
        mods: 0,
      }),
      "\x1bOA",
    );

    // Selection + word selection + line selection + plain-text extraction
    assert.equal(engine.selectWordAt(7, 0), true);
    assert.equal(engine.hasSelection(), true);
    assert.equal(engine.getSelectionText(), "beta");

    assert.equal(engine.selectLineAt(2, 0), true);
    assert.equal(engine.getSelectionText(), "alpha beta gamma");

    assert.equal(engine.setSelection(0, 0, 9, 0), true);
    assert.equal(engine.getSelectionText(), "alpha beta");

    engine.clearSelection();
    assert.equal(engine.hasSelection(), false);
    assert.equal(engine.getSelectionText(), "");

    // Paste encoding without and with DEC mode 2004 bracketed paste
    assert.equal(engine.getMode(C.MODE_BRACKETED_PASTE), false);
    assert.equal(engine.encodePaste("ls -la"), "ls -la");
    engine.write("\x1b[?2004h");
    assert.equal(engine.getMode(C.MODE_BRACKETED_PASTE), true);
    assert.equal(engine.encodePaste("echo hi\n"), "\x1b[200~echo hi\n\x1b[201~");
  } finally {
    engine.dispose();
  }
});

test("color palette, hex parsing, and DOM modifier helpers handle edge cases", () => {
  assert.deepEqual(parseHexRgb("#f8c446"), [248, 196, 70]);
  assert.deepEqual(parseHexRgb("#0af"), [0, 170, 255]);
  assert.deepEqual(parseHexRgb("invalid", [1, 2, 3]), [1, 2, 3]);

  const pal = buildDefaultPalette256({ red: "#ff0011", brightWhite: "#eeeeee" });
  assert.equal(pal.byteLength, 768);
  assert.deepEqual(Array.from(pal.subarray(3, 6)), [255, 0, 17]);
  assert.deepEqual(Array.from(pal.subarray(15 * 3, 16 * 3)), [238, 238, 238]);
  assert.deepEqual(Array.from(pal.subarray(255 * 3, 256 * 3)), [238, 238, 238]);

  const mods = buildGhosttyMods({
    shiftKey: true,
    ctrlKey: true,
    altKey: false,
    metaKey: true,
    getModifierState: (k) => k === "CapsLock",
  });
  assert.equal(mods, C.MOD_SHIFT | C.MOD_CTRL | C.MOD_SUPER | C.MOD_CAPS_LOCK);
});

test("GhosttyTerminal computes symmetric cursor metrics from fontBoundingBox", () => {
  const term = new GhosttyTerminal(wasmModule, { cols: 80, rows: 24, fontSize: 13.5 });
  try {
    term._ctx = {
      font: "",
      textBaseline: "",
      measureText: () => ({
        width: 8.1,
        actualBoundingBoxAscent: 9.8,
        actualBoundingBoxDescent: 0,
        fontBoundingBoxAscent: 13,
        fontBoundingBoxDescent: 3,
      }),
    };
    term._measureMetrics();
    assert.equal(term._cellW, 9);
    assert.equal(term._cellH, 18);
    assert.equal(term._baselineOffset, 14);
    assert.equal(term._ctx.textBaseline, "alphabetic");
    assert.ok(term._cursorTopOffset >= 1, "cursor top must have breathing room from row above");
    assert.ok(
      term._cursorTopOffset + term._cursorHeight <= term._cellH - 1,
      "cursor bottom must stay cleanly inside the cell",
    );
    assert.ok(
      term._cursorHeight >= 13 && term._cursorHeight <= 15,
      `cursor height (${term._cursorHeight}) must match 13.5px font height`,
    );
  } finally {
    term.dispose();
  }
});

test("GhosttyTerminal touch swipe scrolls history without focusing keyboard while tap focuses", () => {
  const prevWindow = globalThis.window;
  const prevDocument = globalThis.document;
  const makeTarget = () => {
    const map = new Map();
    return {
      style: {},
      replaceChildren() {},
      addEventListener(type, fn) {
        if (!map.has(type)) map.set(type, []);
        map.get(type).push(fn);
      },
      removeEventListener(type, fn) {
        const list = map.get(type);
        if (!list) return;
        const idx = list.indexOf(fn);
        if (idx >= 0) list.splice(idx, 1);
      },
      dispatch(type, ev = {}) {
        for (const fn of map.get(type) || []) fn(ev);
      },
    };
  };

  const fakeWin = makeTarget();
  fakeWin.setInterval = () => 1;
  fakeWin.clearInterval = () => {};
  const fakeHost = makeTarget();
  const fakeTa = makeTarget();
  let focusCalls = 0;
  fakeTa.focus = () => {
    focusCalls++;
    globalThis.document.activeElement = fakeTa;
  };
  fakeTa.blur = () => {
    globalThis.document.activeElement = null;
  };

  globalThis.window = fakeWin;
  globalThis.document = { activeElement: null, visibilityState: "visible" };

  const term = new GhosttyTerminal(wasmModule, { cols: 40, rows: 6, scrollback: 200 });
  try {
    term._hostEl = fakeHost;
    term._textarea = fakeTa;
    term._cellH = 16;
    term._isOpen = true;
    term._scheduleRender = () => {};
    term._bindDomEvents();

    // Populate scrollback (> 6 rows)
    for (let i = 0; i < 30; i++) {
      term._engine.writeln(`line ${i}`);
    }
    const before = term._engine.getScrollbar();
    assert.ok(before.total > before.len, "expected scrollback lines");
    assert.equal(before.offset, before.total - before.len, "starts pinned at bottom");

    // 1. Vertical touch swipe down -> scrolls UP into scrollback, NEVER focuses keyboard.
    let prevented = false;
    fakeHost.dispatch("touchstart", { touches: [{ clientX: 50, clientY: 100 }] });
    fakeHost.dispatch("touchmove", {
      touches: [{ clientX: 50, clientY: 180 }],
      preventDefault() {
        prevented = true;
      },
    });
    fakeHost.dispatch("touchend", {});
    // Trailing synthetic mouse/click right after touch must also be ignored.
    fakeHost.dispatch("mousedown", { button: 0, clientX: 50, clientY: 180, preventDefault() {} });
    fakeHost.dispatch("click", {});

    const afterSwipe = term._engine.getScrollbar();
    assert.equal(prevented, true, "swipe inside scrollback must prevent page bounce");
    assert.ok(afterSwipe.offset < before.offset, "swipe down must scroll up into history");
    assert.equal(focusCalls, 0, "scroll swipe must never pop up mobile keyboard");

    // 2. Stationary clean tap -> focuses textarea cleanly and suppresses synthetic mousedown blur.
    let tapPrevented = false;
    fakeHost.dispatch("touchstart", { touches: [{ clientX: 60, clientY: 120 }] });
    fakeHost.dispatch("touchend", {
      preventDefault() {
        tapPrevented = true;
      },
    });
    assert.equal(tapPrevented, true, "stationary tap must suppress delayed synthetic mousedown");
    assert.equal(focusCalls, 1, "stationary tap should focus terminal for typing");
  } finally {
    term.dispose();
    globalThis.window = prevWindow;
    globalThis.document = prevDocument;
  }
});

test("GhosttyTerminal responds to VT100/xterm size queries and scales minCols cleanly", () => {
  const prevWindow = globalThis.window;
  globalThis.window = {
    devicePixelRatio: 3,
    getComputedStyle: () => ({
      paddingLeft: "8px",
      paddingRight: "2px",
      paddingTop: "6px",
      paddingBottom: "6px",
    }),
    setInterval: () => 1,
    clearInterval: () => {},
  };

  const term = new GhosttyTerminal(wasmModule, { cols: 46, rows: 20 });
  const replies = [];
  term.onData((s) => replies.push(s));
  try {
    // 1. Standard ESC[18t and split-chunk ESC[6n queries return live TTY geometry.
    term.write("\x1b[18t");
    assert.equal(replies.shift(), "\x1b[8;20;46t");

    term.write("\x1b[5;12H");
    term.write("\x1b[");
    term.write("6n");
    assert.equal(replies.shift(), "\x1b[5;12R");

    // 2. Narrow 370px mobile host scales down cleanly when minCols=80 is requested.
    term._isOpen = true;
    term._cellW = 8;
    term._cellH = 16;
    term._hostEl = { clientWidth: 370, clientHeight: 350, replaceChildren() {} };
    term._canvas = { width: 0, height: 0, style: {} };
    term._ctx = { setTransform() {}, textBaseline: "" };
    term._scheduleRender = () => {};

    term.setMinCols(80);
    assert.equal(term.cols, 80);
    assert.ok(term.renderScale > 0.5 && term.renderScale < 0.65, `expected scale ~0.56, got ${term.renderScale}`);
    assert.ok(term.rows >= 24, `expected >= 24 rows at scaled 80c, got ${term.rows}`);

    term.setMinCols(0);
    assert.equal(term.renderScale, 1);
    assert.equal(term.cols, 45);
  } finally {
    term.dispose();
    globalThis.window = prevWindow;
  }
});
