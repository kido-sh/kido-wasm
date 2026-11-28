export const FORK_TOOLTIP_DEFAULT =
  "Clone live VM 1 into a second browser worker. Playground caps at 2 VMs for tab RAM, while native kido fork scales with OS copy-on-write.";

export const FORK_TOOLTIP_CAP_REACHED =
  "Browser limit: 2 VMs active. Close VM 2 to fork again.";

export function normalizeFocusedVmId(vmId, forkOpen) {
  return forkOpen && vmId === 2 ? 2 : 1;
}

export function formatMiB(bytes) {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function formatMs(ms) {
  const rounded = Math.max(1, Math.round(Number(ms) || 0));
  return `${rounded} ms`;
}

function pad2(n) {
  return String(n).padStart(2, "0");
}

export function formatSnapshotFilename(vmId, date = new Date()) {
  const safeVmId = vmId === 2 ? 2 : 1;
  const d = date instanceof Date ? date : new Date(date);
  const stamp =
    `${d.getUTCFullYear()}` +
    `${pad2(d.getUTCMonth() + 1)}` +
    `${pad2(d.getUTCDate())}-` +
    `${pad2(d.getUTCHours())}` +
    `${pad2(d.getUTCMinutes())}` +
    `${pad2(d.getUTCSeconds())}`;
  return `kido-darwin-vm${safeVmId}-${stamp}.kwsn`;
}

export function resolveTargetVmId(state, explicitVmId = null) {
  if (explicitVmId === 2) {
    return state.forkOpen ? 2 : null;
  }
  if (explicitVmId === 1) {
    return 1;
  }
  return normalizeFocusedVmId(state.focusedVmId, state.forkOpen);
}

export function canStartFork(state) {
  return Boolean(
    state.vm1Ready &&
      state.hasPrimaryBootInfo &&
      !state.forkOpen &&
      !state.vmOpInFlight,
  );
}

export function canStartSnapshot(state, explicitVmId = null) {
  if (state.vmOpInFlight) return false;
  const targetVmId = resolveTargetVmId(state, explicitVmId);
  if (targetVmId === 2) {
    return Boolean(state.forkOpen && state.vm2Ready);
  }
  if (targetVmId === 1) {
    return Boolean(state.vm1Ready);
  }
  return false;
}

export function canStartRestore(state, explicitVmId = null) {
  if (!state.savedSnapshot) return false;
  return canStartSnapshot(state, explicitVmId);
}

export function computeToolbarState(state) {
  const forkOpen = Boolean(state.forkOpen);
  const vm1Ready = Boolean(state.vm1Ready);
  const vm2Ready = Boolean(state.vm2Ready);
  const targetVmId = normalizeFocusedVmId(state.focusedVmId, forkOpen);
  const targetReady = targetVmId === 2 ? vm2Ready : vm1Ready;
  const op = state.vmOpInFlight || null;
  const busy = op !== null;
  const saved = state.savedSnapshot || null;
  const savedSourceVmId = saved && saved.sourceVmId === 2 ? 2 : 1;

  const snapshotLabel =
    op && op.op === "snapshot"
      ? forkOpen
        ? `Saving (VM ${op.vmId})...`
        : "Saving..."
      : forkOpen
        ? `Snapshot (VM ${targetVmId})`
        : "Snapshot";

  const snapshotTitle = targetReady
    ? `Save live VM ${targetVmId} checkpoint in browser memory`
    : `VM ${targetVmId} is not ready for snapshot`;

  const restoreLabel =
    op && op.op === "restore"
      ? forkOpen
        ? `Restoring (VM ${op.vmId})...`
        : "Restoring..."
      : forkOpen
        ? `Restore (VM ${targetVmId})`
        : "Restore";

  let restoreTitle;
  if (!saved) {
    restoreTitle = "Take a snapshot first";
  } else if (!targetReady) {
    restoreTitle = `VM ${targetVmId} is not ready to restore`;
  } else if (!forkOpen && savedSourceVmId === 1) {
    restoreTitle = `Roll back VM 1 to saved checkpoint (${formatMiB(saved.bytesLen)})`;
  } else {
    restoreTitle = `Restore saved VM ${savedSourceVmId} checkpoint (${formatMiB(saved.bytesLen)}) into VM ${targetVmId}`;
  }

  const forkLabel = op && op.op === "fork" ? "Forking..." : "Fork";
  const forkDisabled = !canStartFork(state);
  const forkTitle = forkOpen ? FORK_TOOLTIP_CAP_REACHED : FORK_TOOLTIP_DEFAULT;

  const snapPillText = saved
    ? forkOpen || savedSourceVmId === 2
      ? `VM ${savedSourceVmId} snap ${formatMs(saved.captureMs)} (${formatMiB(saved.bytesLen)})`
      : `Snap ${formatMs(saved.captureMs)} (${formatMiB(saved.bytesLen)})`
    : "";

  const downloadFilename = saved ? saved.filename || `kido-darwin-vm${savedSourceVmId}.kwsn` : "";

  return {
    targetVmId,
    snapshot: {
      disabled: busy || !targetReady,
      label: snapshotLabel,
      title: snapshotTitle,
    },
    restore: {
      disabled: busy || !targetReady || !saved,
      label: restoreLabel,
      title: restoreTitle,
    },
    fork: {
      disabled: forkDisabled,
      label: forkLabel,
      title: forkTitle,
    },
    download: {
      hidden: !saved,
      disabled: busy || !saved,
      title: saved
        ? `Download saved VM ${savedSourceVmId} .kwsn snapshot (${downloadFilename})`
        : "Download saved .kwsn snapshot",
      ariaLabel: saved
        ? `Download saved VM ${savedSourceVmId} snapshot`
        : "Download saved snapshot",
    },
    snapPill: {
      hidden: !saved,
      text: snapPillText,
    },
    panes: {
      primaryActive: targetVmId === 1,
      forkActive: forkOpen && targetVmId === 2,
      primaryShowFocusedBadge: forkOpen && targetVmId === 1,
      forkShowFocusedBadge: forkOpen && targetVmId === 2,
    },
    chipsEnabled: Boolean(vm1Ready || (forkOpen && vm2Ready)),
  };
}
