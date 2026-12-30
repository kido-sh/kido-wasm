import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  PLAYGROUND_PROFILE,
  normalizePlaygroundProfile,
  resolveInitialUrlConfig,
} from "../src/vm-ui-state.js";
import {
  WIN11_BYO_OPFS_DISK_BYTES,
  WIN11_BYO_OPFS_DISK_NAME,
  WIN11_COMPAT_STATEMENT,
  WIN11_DEFAULT_RESOLUTION_ID,
  WIN11_FIRMWARE_NOTE,
  WIN11_LOW_RAM_WARNING,
  WIN11_MICROSOFT_ISO_URL,
  WIN11_RAM_DEFAULT_GB,
  WIN11_RAM_MAX_GB,
  WIN11_RAM_MIN_GB,
  WIN11_RESOLUTION_PRESETS,
  WIN11_VIRTIO_ISO_URL,
  buildWin11ByoBootPlan,
  clampWin11RamGb,
  classifyVirtioDriverFile,
  classifyWin11ImageFile,
  formatBytesHuman,
  formatWin11TopbarStats,
  getWin11RamWarning,
  normalizeWin11Resolution,
  normalizeWin11Vcpus,
  resolveWin11DefaultVcpus,
  resolveWin11FirmwareUrls,
  resolveWin11WispConfig,
  win11RamGbToMib,
  win11RamMibToGb,
} from "../src/win11-byo.js";

const WEB_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

test("clampWin11RamGb enforces integer 4..8 GiB bounds and low-RAM warning", () => {
  assert.equal(WIN11_RAM_MIN_GB, 4);
  assert.equal(WIN11_RAM_MAX_GB, 8);
  assert.equal(WIN11_RAM_DEFAULT_GB, 8);

  assert.equal(clampWin11RamGb(0), 4);
  assert.equal(clampWin11RamGb(-2), 4);
  assert.equal(clampWin11RamGb(2), 4);
  assert.equal(clampWin11RamGb(4), 4);
  assert.equal(clampWin11RamGb(5), 5);
  assert.equal(clampWin11RamGb(6), 6);
  assert.equal(clampWin11RamGb(7), 7);
  assert.equal(clampWin11RamGb(8), 8);
  assert.equal(clampWin11RamGb(12), 8);
  assert.equal(clampWin11RamGb(64), 8);
  assert.equal(clampWin11RamGb("6"), 6);
  assert.equal(clampWin11RamGb("5.6"), 6);
  assert.equal(clampWin11RamGb(""), 8);
  assert.equal(clampWin11RamGb(null), 8);
  assert.equal(clampWin11RamGb(undefined), 8);
  assert.equal(clampWin11RamGb("invalid"), 8);

  assert.equal(win11RamGbToMib(4), 4096);
  assert.equal(win11RamGbToMib(6), 6144);
  assert.equal(win11RamGbToMib(8), 8192);
  assert.equal(win11RamGbToMib(16), 8192);
  assert.equal(win11RamMibToGb(4096), 4);
  assert.equal(win11RamMibToGb(8192), 8);
  assert.equal(win11RamMibToGb(2048), 4);

  assert.equal(getWin11RamWarning(4), WIN11_LOW_RAM_WARNING);
  assert.equal(getWin11RamWarning(2), WIN11_LOW_RAM_WARNING);
  assert.equal(getWin11RamWarning(5), "");
  assert.equal(getWin11RamWarning(6), "");
  assert.equal(getWin11RamWarning(8), "");
});

test("vCPU defaults and preset selection respect host hardwareConcurrency capped at 8", () => {
  assert.equal(resolveWin11DefaultVcpus(2), 4);
  assert.equal(resolveWin11DefaultVcpus(4), 4);
  assert.equal(resolveWin11DefaultVcpus(6), 6);
  assert.equal(resolveWin11DefaultVcpus(8), 8);
  assert.equal(resolveWin11DefaultVcpus(16), 8);
  assert.equal(resolveWin11DefaultVcpus(undefined), 8);

  assert.equal(normalizeWin11Vcpus(4, 16), 4);
  assert.equal(normalizeWin11Vcpus(6, 16), 6);
  assert.equal(normalizeWin11Vcpus(8, 16), 8);
  assert.equal(normalizeWin11Vcpus(12, 16), 8);
  assert.equal(normalizeWin11Vcpus(0, 6), 6);
});

test("resolution presets default to 1280x720 and map 1080p and 800x600 EDK2 firmware files", () => {
  assert.equal(WIN11_DEFAULT_RESOLUTION_ID, "1280x720");
  assert.equal(normalizeWin11Resolution("").id, "1280x720");
  assert.equal(normalizeWin11Resolution("720p").id, "1280x720");
  assert.equal(normalizeWin11Resolution("1280x720").firmwareFile, "AAVMF_CODE_720p.fd");
  assert.equal(normalizeWin11Resolution("1280x720").varsFile, "AAVMF_VARS_720p.fd");

  assert.equal(normalizeWin11Resolution("1080p").id, "1920x1080");
  assert.equal(normalizeWin11Resolution("1920x1080").firmwareFile, "AAVMF_CODE_1080p.fd");
  assert.equal(normalizeWin11Resolution("1920x1080").varsFile, "AAVMF_VARS_1080p.fd");

  assert.equal(normalizeWin11Resolution("800x600").id, "800x600");
  assert.equal(normalizeWin11Resolution("svga").firmwareFile, "AAVMF_CODE.no-secboot.fd");
  assert.equal(normalizeWin11Resolution("svga").varsFile, "AAVMF_VARS.fd");

  const fw1080 = resolveWin11FirmwareUrls("1920x1080", "http://127.0.0.1:4173/uefi-local/edk2/usr/share/AAVMF");
  assert.equal(
    fw1080.firmwareUrl,
    "http://127.0.0.1:4173/uefi-local/edk2/usr/share/AAVMF/AAVMF_CODE_1080p.fd",
  );
  assert.equal(
    fw1080.varsUrl,
    "http://127.0.0.1:4173/uefi-local/edk2/usr/share/AAVMF/AAVMF_VARS_1080p.fd",
  );
});

test("profile dropdown and URL routing resolve Minimal, EMLX, and Windows 11 entrypoints", () => {
  assert.equal(normalizePlaygroundProfile("minimal"), PLAYGROUND_PROFILE.MINIMAL);
  assert.equal(normalizePlaygroundProfile("emlx"), PLAYGROUND_PROFILE.EMLX);
  assert.equal(normalizePlaygroundProfile("win11"), PLAYGROUND_PROFILE.WIN11);
  assert.equal(normalizePlaygroundProfile("windows11"), PLAYGROUND_PROFILE.WIN11);

  assert.deepEqual(resolveInitialUrlConfig("?profile=win11", "/"), {
    profile: PLAYGROUND_PROFILE.WIN11,
    bootMode: "cold",
  });
  assert.deepEqual(resolveInitialUrlConfig("", "/win11"), {
    profile: PLAYGROUND_PROFILE.WIN11,
    bootMode: "cold",
  });
  assert.deepEqual(resolveInitialUrlConfig("", "/win11/"), {
    profile: PLAYGROUND_PROFILE.WIN11,
    bootMode: "cold",
  });
  assert.deepEqual(
    resolveInitialUrlConfig("?uefi=1&uefi_manifest=/uefi-local/manifest.json&cpus=8&ram=8192", "/"),
    {
      profile: PLAYGROUND_PROFILE.WIN11,
      bootMode: "cold",
    },
  );
  assert.deepEqual(resolveInitialUrlConfig("?profile=emlx", "/"), {
    profile: PLAYGROUND_PROFILE.EMLX,
    bootMode: "instant",
  });
});

test("drag-and-drop file classifiers and BYO boot plan builder handle .iso, .img, virtio-win.iso, and OPFS resume", () => {
  const isoFile = { name: "Win11_26H2_Arm64.iso", size: 8_528_523_264 };
  const imgFile = { name: "win11-arm64.img", size: 34_359_738_368 };
  const virtioFile = { name: "virtio-win-0.1.271.iso", size: 877_373_440 };

  const isoCls = classifyWin11ImageFile(isoFile);
  assert.equal(isoCls.ok, true);
  assert.equal(isoCls.kind, "iso");
  assert.equal(isoCls.blockSize, 2048);
  assert.equal(isoCls.readOnly, true);

  const imgCls = classifyWin11ImageFile(imgFile);
  assert.equal(imgCls.ok, true);
  assert.equal(imgCls.kind, "disk");
  assert.equal(imgCls.blockSize, 512);
  assert.equal(imgCls.readOnly, false);

  assert.equal(classifyWin11ImageFile({ name: "readme.txt", size: 4096 }).ok, false);
  assert.equal(classifyWin11ImageFile({ name: "empty.img", size: 0 }).ok, false);
  assert.equal(classifyVirtioDriverFile(virtioFile).ok, true);
  assert.equal(classifyVirtioDriverFile({ name: "bad.zip", size: 4096 }).ok, false);

  // ISO + virtio-win.iso boot plan mounts ISO (2048B RO direct) + 40 GiB OPFS target + virtio-win.iso.
  const isoPlan = buildWin11ByoBootPlan({
    primaryFile: isoFile,
    virtioFile,
    ramGb: 8,
    cpus: 8,
    resolutionId: "1280x720",
    firmwareBaseUrl: "http://127.0.0.1:4173/uefi-local/edk2/usr/share/AAVMF/",
    netEnabled: true,
    defaultWispUrl: "ws://127.0.0.1:8787/",
    pageProtocol: "http:",
  });
  assert.equal(isoPlan.ok, true);
  assert.equal(isoPlan.ramMib, 8192);
  assert.equal(isoPlan.blockSize, 2048);
  assert.equal(isoPlan.diskReadOnly, true);
  assert.equal(isoPlan.directLocalFile, true);
  assert.equal(isoPlan.enableNet, true);
  assert.equal(isoPlan.wispUrl, "ws://127.0.0.1:8787/");
  assert.equal(isoPlan.extraDisks.length, 2);
  assert.equal(isoPlan.extraDisks[0].diskId, 1);
  assert.equal(isoPlan.extraDisks[0].fileName, WIN11_BYO_OPFS_DISK_NAME);
  assert.equal(isoPlan.extraDisks[0].totalBytes, WIN11_BYO_OPFS_DISK_BYTES);
  assert.equal(isoPlan.extraDisks[0].readOnly, false);
  assert.equal(isoPlan.extraDisks[1].diskId, 2);
  assert.equal(isoPlan.extraDisks[1].diskFile, virtioFile);
  assert.equal(isoPlan.extraDisks[1].directLocalFile, true);

  // Pre-installed .img boot plan mounts writable 512B OPFS CoW overlay directly.
  const imgPlan = buildWin11ByoBootPlan({
    primaryFile: imgFile,
    ramGb: 4,
    cpus: 6,
    resolutionId: "1920x1080",
    firmwareBaseUrl: "https://assets.play.kido.sh/uefi/",
    netEnabled: false,
    pageProtocol: "https:",
  });
  assert.equal(imgPlan.ok, true);
  assert.equal(imgPlan.ramMib, 4096);
  assert.equal(imgPlan.cpus, 6);
  assert.equal(imgPlan.blockSize, 512);
  assert.equal(imgPlan.diskReadOnly, false);
  assert.equal(imgPlan.directLocalFile, false);
  assert.equal(imgPlan.enableNet, false);
  assert.equal(imgPlan.wispUrl, null);
  assert.equal(imgPlan.firmwareUrl, "https://assets.play.kido.sh/uefi/AAVMF_CODE_1080p.fd");

  // Resume existing OPFS disk plan requires no primaryFile.
  const resumePlan = buildWin11ByoBootPlan({
    mode: "resume",
    resumeOpfsDisk: { fileName: "win11-pro-arm64.img", sizeBytes: 34_359_738_368 },
    ramGb: 8,
    cpus: 8,
    resolutionId: "1280x720",
    firmwareBaseUrl: "http://127.0.0.1:4173/uefi-local/edk2/usr/share/AAVMF/",
    netEnabled: true,
    defaultWispUrl: "ws://127.0.0.1:8787/",
    pageProtocol: "http:",
  });
  assert.equal(resumePlan.ok, true);
  assert.equal(resumePlan.opfsDiskName, "win11-pro-arm64.img");
  assert.equal(resumePlan.diskFile, null);
  assert.equal(resumePlan.resetDisk, false);

  // HTTPS rejects insecure ws:// Wisp relay override.
  const badWisp = resolveWin11WispConfig({
    enabled: true,
    customUrl: "ws://example.com:8787/",
    pageProtocol: "https:",
  });
  assert.equal(badWisp.enableNet, false);
  assert.ok(badWisp.error.includes("wss://"));
});

test("Win11 UI copy, topbar telemetry, and HTML contain zero forbidden punctuation and CSS kills canvas focus ring", () => {
  const topbar = formatWin11TopbarStats({
    cpus: 8,
    ramMib: 8192,
    mips: 1420,
    peakMips: 12370,
    sabAvailable: true,
    width: 1280,
    height: 720,
    fps: 30,
    hasFrames: true,
  });
  assert.equal(topbar.sysText, "8 vCPUs | 8 GB | 1.42k MIPS (peak 12.37k) | SAB ON");
  assert.equal(topbar.dispText, "1280x720 | 30 fps");

  const idleTopbar = formatWin11TopbarStats({
    cpus: 4,
    ramMib: 4096,
    mips: 0,
    peakMips: 0,
    sabAvailable: false,
    width: 1920,
    height: 1080,
    fps: 0,
    hasFrames: false,
  });
  assert.equal(idleTopbar.sysText, "4 vCPUs | 4 GB | 0.0 MIPS (peak 0.0) | SAB OFF");
  assert.equal(idleTopbar.dispText, "1920x1080 | 0 fps");

  // Enforce plain ASCII punctuation (no middle dot, em-dash, en-dash, or fake -- dashes).
  const forbiddenRe = /[\u2013\u2014\u00b7]|--/;
  const copySamples = [
    WIN11_COMPAT_STATEMENT,
    WIN11_LOW_RAM_WARNING,
    WIN11_FIRMWARE_NOTE,
    WIN11_MICROSOFT_ISO_URL,
    WIN11_VIRTIO_ISO_URL,
    topbar.sysText,
    topbar.dispText,
    idleTopbar.sysText,
    idleTopbar.dispText,
    formatBytesHuman(8_528_523_264),
    ...Object.values(WIN11_RESOLUTION_PRESETS).flatMap((p) => [p.label, p.shortLabel]),
  ];
  for (const s of copySamples) {
    assert.equal(forbiddenRe.test(s), false, `disallowed punctuation in: ${s}`);
  }

  // Verify newly added Win11 HTML markup has no forbidden punctuation in visible copy.
  const html = fs.readFileSync(path.join(WEB_ROOT, "index.html"), "utf8");
  const win11SectionStart = html.indexOf('id="win11-setup-view"');
  const win11SectionEnd = html.indexOf('id="pane-gpu-canvas"');
  assert.ok(win11SectionStart > 0 && win11SectionEnd > win11SectionStart);
  const win11VisibleText = html
    .slice(win11SectionStart, win11SectionEnd)
    .replace(/<[^>]+>/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  assert.equal(forbiddenRe.test(win11VisibleText), false, `disallowed punctuation in Win11 HTML: ${win11VisibleText}`);

  // Verify canvas focus ring suppression and host cursor hiding exist in styles.css.
  const css = fs.readFileSync(path.join(WEB_ROOT, "src/styles.css"), "utf8");
  assert.match(css, /#gpu-canvas-wrap:focus[\s\S]*outline:\s*none;/);
  assert.match(css, /\.gpu-canvas:focus[\s\S]*outline:\s*none;/);
  assert.match(css, /#pane-gpu-canvas:focus[\s\S]*outline:\s*none;/);
  assert.match(css, /\.gpu-canvas-body\.is-guest-cursor \.gpu-canvas[\s\S]*cursor:\s*none;/);
  assert.ok(html.includes('id="btn-win11-lock-mouse"'));
  assert.ok(html.includes('id="btn-lock-mouse-gpu-canvas"'));
});
