import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const API_KEYS_URL = "https://platform.nuvalab.ai/dashboard/keys";
const NUVA_NODE_TYPES = new Set(["NuvaMiniMaxH3Video", "NuvaMiniMaxH3TurboVideo"]);
const SETUP_WIDGET_NAME = "Set up Nuva API Key →";
const SETUP_WIDGET_TAG = "__nuvaApiKeySetupWidget";
const SUMMARY_WIDGET_TAG = "__nuvaSummaryWidget";
const SUMMARY_ELEMENT_TAG = "__nuvaSummaryElement";

const el = (tag, props = {}) => Object.assign(document.createElement(tag), props);

let cachedKeyStatus = null;
let pendingKeyStatus = null;
let statusVersion = 0;
let activeFallbackNotice = null;
const trackedNuvaNodes = new Set();

function formatStatus(status) {
  if (!status) {
    return "Unable to read Nuva API key status.";
  }
  if (status.file_storage_allowed === false) {
    return status.configured
      ? `Multi-user mode: active from NUVA_API_KEY env var (${status.masked_key}). File storage disabled.`
      : "Multi-user mode: file-backed BYOK storage is disabled. Configure NUVA_API_KEY on the server.";
  }
  if (!status.configured) {
    return "Not configured. Paste your Nuva API key below or set NUVA_API_KEY.";
  }
  return status.source === "env"
    ? `Active from NUVA_API_KEY env var (${status.masked_key}).`
    : `Saved privately on server (${status.masked_key}) outside ComfyUI public user-data.`;
}

function isNuvaNode(node) {
  const nodeType = node?.comfyClass || node?.type;
  return typeof nodeType === "string" && NUVA_NODE_TYPES.has(nodeType);
}

function showFallbackSetupNotice() {
  try {
    if (typeof app?.extensionManager?.toast?.add === "function") {
      app.extensionManager.toast.add({
        severity: "info",
        summary: "Nuva API Key Setup",
        detail: `Open ComfyUI Settings -> Nuva to save your API key, or create one at ${API_KEYS_URL}`,
        life: 8000,
      });
    }
  } catch {
    // Fall through to the clickable DOM notice below.
  }

  try {
    if (typeof document === "undefined" || !document.body) return;
    if (activeFallbackNotice && activeFallbackNotice.isConnected) {
      activeFallbackNotice.remove();
    }
    const toast = el("div", {
      style: [
        "position:fixed",
        "right:20px",
        "bottom:20px",
        "z-index:10000",
        "max-width:360px",
        "padding:12px 14px",
        "border-radius:8px",
        "background:#1e222a",
        "color:#f3f4f6",
        "border:1px solid #3b4252",
        "box-shadow:0 8px 24px rgba(0,0,0,0.35)",
        "font:13px/1.45 system-ui,sans-serif",
      ].join(";"),
    });
    const header = el("div", {
      style: "display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px;font-weight:600;",
    });
    const title = el("span", { textContent: "Set up Nuva API Key" });
    const closeBtn = el("button", {
      type: "button",
      textContent: "×",
      ariaLabel: "Dismiss",
      style: "background:none;border:none;color:#9ca3af;cursor:pointer;font-size:16px;padding:0 4px;",
    });
    closeBtn.addEventListener("click", () => toast.remove());
    header.append(title, closeBtn);

    const body = el("div", {
      textContent: "Open ComfyUI Settings -> Nuva to paste your server-side API key, or get one at ",
    });
    const link = el("a", {
      href: API_KEYS_URL,
      target: "_blank",
      rel: "noopener noreferrer",
      textContent: "platform.nuvalab.ai/dashboard/keys",
      style: "color:#7dd3fc;text-decoration:underline;",
    });
    body.append(link, ".");
    toast.append(header, body);
    document.body.appendChild(toast);
    activeFallbackNotice = toast;
    window.setTimeout(() => {
      if (toast.isConnected) toast.remove();
    }, 10000);
  } catch {
    // Never throw from fallback UI notification.
  }
}

function focusNuvaSettingsTab() {
  try {
    if (typeof document === "undefined" || typeof document.querySelectorAll !== "function") {
      return;
    }
    const maxAttempts = 10;
    const retryDelayMs = 50;
    const trySelect = (attempt) => {
      try {
        const dialogScope = document.querySelectorAll('[role="dialog"], .p-dialog, dialog[open]');
        const selector = 'button, [role="option"], [role="tab"], [role="treeitem"], li, a, span';
        for (const root of Array.from(dialogScope)) {
          if (typeof root?.querySelectorAll !== "function") continue;
          const candidates = root.querySelectorAll(selector);
          for (const item of candidates) {
            if ((item?.textContent || "").trim() !== "Nuva") continue;
            const clickable = item.closest?.('button, [role="option"], [role="tab"], [role="treeitem"], li, a') || item;
            if (typeof clickable?.click === "function") {
              clickable.click();
              return;
            }
          }
        }
      } catch {
        return;
      }
      if (attempt + 1 < maxAttempts && typeof window?.setTimeout === "function") {
        window.setTimeout(() => trySelect(attempt + 1), retryDelayMs);
      }
    };
    if (typeof window?.setTimeout === "function") {
      window.setTimeout(() => trySelect(0), 25);
    } else {
      trySelect(0);
    }
  } catch {
    // Best-effort tab focus; never block Settings dialog opening.
  }
}

async function openNuvaSettings() {
  const strategies = [
    () => (
      typeof app?.extensionManager?.dialog?.showSettingsDialog === "function"
        ? app.extensionManager.dialog.showSettingsDialog()
        : undefined
    ),
    () => (
      typeof app?.extensionManager?.command?.execute === "function"
        ? app.extensionManager.command.execute("Comfy.ShowSettingsDialog")
        : undefined
    ),
    () => (
      typeof app?.ui?.settings?.show === "function"
        ? app.ui.settings.show()
        : undefined
    ),
  ];

  const availableChecks = [
    () => typeof app?.extensionManager?.dialog?.showSettingsDialog === "function",
    () => typeof app?.extensionManager?.command?.execute === "function",
    () => typeof app?.ui?.settings?.show === "function",
  ];

  for (let i = 0; i < strategies.length; i += 1) {
    if (!availableChecks[i]()) continue;
    try {
      await Promise.resolve(strategies[i]());
      focusNuvaSettingsTab();
      return;
    } catch {
      // Try next Settings dialog strategy across ComfyUI frontend versions.
    }
  }
  showFallbackSetupNotice();
}

function resizeNodeSafely(node) {
  try {
    const minSize = node?.computeSize?.();
    if (Array.isArray(minSize) && Array.isArray(node.size)) {
      node.size[0] = Math.max(node.size[0] || 0, minSize[0]);
      node.size[1] = Math.max(minSize[1], node.size[1] || 0);
    }
    node?.setDirtyCanvas?.(true, true);
  } catch {
    // Ignore canvas resize errors on detached/older graph instances.
  }
}

function addSetupWidget(node) {
  if (!isNuvaNode(node) || typeof node?.addWidget !== "function") return;
  if (Array.isArray(node.widgets) && node.widgets.some((w) => w && w[SETUP_WIDGET_TAG])) {
    return;
  }
  try {
    const widget = node.addWidget(
      "button",
      SETUP_WIDGET_NAME,
      null,
      () => { void openNuvaSettings(); },
      { serialize: false },
    );
    if (widget && typeof widget === "object") {
      widget[SETUP_WIDGET_TAG] = true;
      widget.serialize = false;
      widget.options = { ...(widget.options || {}), serialize: false };
    }
    resizeNodeSafely(node);
  } catch {
    // Never break node creation on incompatible frontend builds.
  }
}

function removeSetupWidget(node) {
  if (!Array.isArray(node?.widgets)) return;
  const idx = node.widgets.findIndex((w) => w && w[SETUP_WIDGET_TAG]);
  if (idx === -1) return;
  try {
    node.widgets.splice(idx, 1);
    const minSize = node.computeSize?.();
    if (Array.isArray(minSize) && Array.isArray(node.size)) {
      node.size[1] = Math.max(minSize[1], node.size[1] - 28);
    }
    node.setDirtyCanvas?.(true, true);
  } catch {
    // Ignore resize errors on detached/older graph instances.
  }
}

function syncNodeSetupWidget(node, status) {
  if (!isNuvaNode(node) || !status) return;
  if (status.configured === false) {
    addSetupWidget(node);
  } else if (status.configured === true) {
    removeSetupWidget(node);
  }
}

function collectGraphNuvaNodes(graph, out, visitedGraphs) {
  if (!graph || typeof graph !== "object" || visitedGraphs.has(graph)) return;
  visitedGraphs.add(graph);

  const nodes = graph._nodes;
  if (Array.isArray(nodes)) {
    for (const node of nodes) {
      if (isNuvaNode(node)) out.add(node);
      if (node?.subgraph && typeof node.subgraph === "object") {
        collectGraphNuvaNodes(node.subgraph, out, visitedGraphs);
      }
    }
  }

  const subgraphs = graph.subgraphs;
  if (subgraphs && typeof subgraphs === "object") {
    const iterable = typeof subgraphs.values === "function"
      ? subgraphs.values()
      : Array.isArray(subgraphs)
        ? subgraphs
        : Object.values(subgraphs);
    for (const sub of iterable) {
      collectGraphNuvaNodes(sub, out, visitedGraphs);
    }
  }
}

function syncAllNuvaNodes(status) {
  if (!status) return;
  try {
    const targets = new Set(trackedNuvaNodes);
    const visitedGraphs = new Set();
    collectGraphNuvaNodes(app?.graph, targets, visitedGraphs);
    if (app?.canvas?.graph && app.canvas.graph !== app.graph) {
      collectGraphNuvaNodes(app.canvas.graph, targets, visitedGraphs);
    }
    for (const node of targets) {
      attachNuvaNodeLifecycle(node);
      syncNodeSetupWidget(node, status);
    }
  } catch {
    // Ignore graph traversal errors if graph is not initialized yet.
  }
}

function renderExecutionSummary(node, text) {
  if (!isNuvaNode(node)) return;
  const content = Array.isArray(text)
    ? text.filter((item) => typeof item === "string" && item.trim()).join("\n")
    : typeof text === "string"
      ? text.trim()
      : "";
  if (!content) return;

  try {
    let existing = Array.isArray(node.widgets)
      ? node.widgets.find((w) => w && w[SUMMARY_WIDGET_TAG])
      : null;
    if (existing) {
      if (existing[SUMMARY_ELEMENT_TAG]) {
        existing[SUMMARY_ELEMENT_TAG].textContent = content;
      }
      existing.value = content;
      resizeNodeSafely(node);
      return;
    }

    if (typeof node.addDOMWidget === "function" && typeof document !== "undefined") {
      const box = el("pre", {
        textContent: content,
        style: [
          "margin:0",
          "padding:6px 8px",
          "font:11px/1.35 monospace",
          "white-space:pre-wrap",
          "word-break:break-word",
          "overflow:auto",
          "border-radius:6px",
          "background:rgba(0,0,0,0.22)",
          "border:1px solid rgba(128,128,128,0.3)",
          "color:inherit",
          "max-height:140px",
          "user-select:text",
        ].join(";"),
      });
      const widget = node.addDOMWidget("nuva_summary", "customtext", box, { serialize: false });
      if (widget && typeof widget === "object") {
        widget[SUMMARY_WIDGET_TAG] = true;
        widget[SUMMARY_ELEMENT_TAG] = box;
        widget.value = content;
        widget.serialize = false;
        widget.options = { ...(widget.options || {}), serialize: false };
      }
      resizeNodeSafely(node);
    }
  } catch {
    // Never break execution UI on incompatible frontend builds.
  }
}

function restoreOutputsOnNodes(nodeOutputs) {
  if (!nodeOutputs || typeof nodeOutputs !== "object") return;
  try {
    const targets = new Set(trackedNuvaNodes);
    const visitedGraphs = new Set();
    collectGraphNuvaNodes(app?.graph, targets, visitedGraphs);
    if (app?.canvas?.graph && app.canvas.graph !== app.graph) {
      collectGraphNuvaNodes(app.canvas.graph, targets, visitedGraphs);
    }
    for (const node of targets) {
      attachNuvaNodeLifecycle(node);
      const locatorId = typeof node?.getLocatorId === "function" ? String(node.getLocatorId()) : null;
      const key = node?.id !== undefined && node?.id !== null ? String(node.id) : null;
      const out = (locatorId && nodeOutputs[locatorId]) || (key && nodeOutputs[key]) || null;
      if (out && out.text !== undefined) {
        renderExecutionSummary(node, out.text);
      }
    }
  } catch {
    // Never break workflow restore on incompatible frontend builds.
  }
}

function attachNuvaNodeLifecycle(node) {
  if (!isNuvaNode(node)) return;
  trackedNuvaNodes.add(node);

  if (!node.__nuvaLifecycleBound) {
    node.__nuvaLifecycleBound = true;
    const origOnRemoved = node.onRemoved;
    node.onRemoved = function onRemovedNuva(...args) {
      trackedNuvaNodes.delete(this);
      return origOnRemoved?.apply(this, args);
    };
    const origOnExecuted = node.onExecuted;
    node.onExecuted = function onExecutedNuva(message, ...rest) {
      if (message && message.text !== undefined) {
        renderExecutionSummary(this, message.text);
      }
      return origOnExecuted?.apply(this, [message, ...rest]);
    };
  }
}

function commitKeyStatus(data, { isMutation = false, reqVersion = statusVersion } = {}) {
  if (!data || typeof data !== "object") return cachedKeyStatus;
  if (isMutation) {
    statusVersion += 1;
    cachedKeyStatus = data;
    syncAllNuvaNodes(data);
    return data;
  }
  if (reqVersion !== statusVersion) {
    return cachedKeyStatus;
  }
  cachedKeyStatus = data;
  syncAllNuvaNodes(data);
  return data;
}

async function fetchKeyStatus({ force = false } = {}) {
  if (!force && cachedKeyStatus !== null) {
    return cachedKeyStatus;
  }
  if (!force && pendingKeyStatus) {
    return pendingKeyStatus;
  }
  const reqVersion = statusVersion;
  pendingKeyStatus = (async () => {
    try {
      const resp = await api.fetchApi("/nuva/api-key", { method: "GET" });
      if (!resp.ok) return cachedKeyStatus;
      const data = await resp.json().catch(() => null);
      return commitKeyStatus(data, { isMutation: false, reqVersion });
    } catch {
      return cachedKeyStatus;
    } finally {
      pendingKeyStatus = null;
    }
  })();
  return pendingKeyStatus;
}

function createApiKeySettingControl() {
  const container = el("div", { style: "display:flex;flex-direction:column;gap:8px;min-width:280px;" });
  const statusLine = el("div", { style: "font-size:12px;opacity:0.85;", textContent: "Checking key status..." });
  const row = el("div", { style: "display:flex;gap:6px;align-items:center;" });
  const input = el("input", {
    type: "password",
    autocomplete: "off",
    spellcheck: false,
    placeholder: "Paste Nuva API key...",
    style: "flex:1;padding:6px 10px;border:1px solid rgba(128,128,128,0.4);border-radius:6px;background:rgba(128,128,128,0.12);color:inherit;",
  });
  const saveBtn = el("button", {
    type: "button",
    textContent: "Save",
    style: "background:#10b981;color:#052e16;border:none;border-radius:6px;padding:6px 12px;font-weight:600;cursor:pointer;",
  });
  const clearBtn = el("button", {
    type: "button",
    textContent: "Clear",
    style: "border:1px solid rgba(128,128,128,0.4);border-radius:6px;padding:6px 12px;background:transparent;color:inherit;cursor:pointer;",
  });
  const helpLink = el("a", {
    href: API_KEYS_URL,
    target: "_blank",
    rel: "noopener noreferrer",
    textContent: "Manage API keys on platform.nuvalab.ai",
    style: "font-size:12px;color:#34d399;text-decoration:underline;",
  });

  function renderStatus(data) {
    statusLine.textContent = formatStatus(data);
    const disabled = Boolean(data && data.file_storage_allowed === false);
    input.disabled = disabled;
    saveBtn.disabled = disabled;
    clearBtn.disabled = disabled;
    if (saveBtn.style && typeof saveBtn.style === "object") {
      saveBtn.style.opacity = disabled ? "0.5" : "1";
      saveBtn.style.cursor = disabled ? "not-allowed" : "pointer";
    }
    if (clearBtn.style && typeof clearBtn.style === "object") {
      clearBtn.style.opacity = disabled ? "0.5" : "1";
      clearBtn.style.cursor = disabled ? "not-allowed" : "pointer";
    }
  }

  async function callRoute(method, body) {
    const isMutation = method !== "GET";
    const reqVersion = statusVersion;
    const opts = body === undefined
      ? { method }
      : { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
    const resp = await api.fetchApi("/nuva/api-key", opts);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      if (isMutation || reqVersion === statusVersion) {
        statusLine.textContent = data.error || `Request failed (HTTP ${resp.status}).`;
      }
      return false;
    }
    const effective = commitKeyStatus(data, { isMutation, reqVersion });
    renderStatus(effective || data);
    return true;
  }

  saveBtn.addEventListener("click", async () => {
    const key = input.value.trim();
    if (!key) {
      statusLine.textContent = "Enter a non-empty Nuva API key before saving.";
      return;
    }
    saveBtn.disabled = true;
    try {
      if (await callRoute("POST", { api_key: key })) input.value = "";
    } catch {
      statusLine.textContent = "Network error while saving Nuva API key.";
    } finally {
      if (!input.disabled) saveBtn.disabled = false;
    }
  });

  clearBtn.addEventListener("click", async () => {
    clearBtn.disabled = true;
    try {
      if (await callRoute("DELETE")) input.value = "";
    } catch {
      statusLine.textContent = "Network error while clearing Nuva API key.";
    } finally {
      if (!input.disabled) clearBtn.disabled = false;
    }
  });

  row.append(input, saveBtn, clearBtn);
  container.append(statusLine, row, helpLink);
  void callRoute("GET").catch(() => {
    if (cachedKeyStatus !== null) {
      renderStatus(cachedKeyStatus);
    } else {
      statusLine.textContent = "Unable to reach ComfyUI server for Nuva key status.";
    }
  });
  return container;
}

app.registerExtension({
  name: "Nuva.Platform.Settings",
  settings: [
    {
      id: "Nuva.ApiKey",
      name: "Nuva Platform API Key (Server-Side)",
      category: ["Nuva", "Authentication", "API Key"],
      tooltip: "Stored privately outside ComfyUI public user-data with 0600 permissions. Never embedded in workflow JSON.",
      type: () => createApiKeySettingControl(),
      defaultValue: "",
    },
  ],
  nodeCreated(node) {
    if (!isNuvaNode(node)) return;
    attachNuvaNodeLifecycle(node);
    if (cachedKeyStatus !== null) {
      syncNodeSetupWidget(node, cachedKeyStatus);
      return;
    }
    void fetchKeyStatus().then((status) => {
      syncNodeSetupWidget(node, cachedKeyStatus ?? status);
    }).catch(() => {});
  },
  afterConfigureGraph() {
    if (cachedKeyStatus !== null) {
      syncAllNuvaNodes(cachedKeyStatus);
    } else {
      void fetchKeyStatus().catch(() => {});
    }
    if (app?.nodeOutputs) {
      restoreOutputsOnNodes(app.nodeOutputs);
    }
  },
  onNodeOutputsUpdated(nodeOutputs) {
    restoreOutputsOnNodes(nodeOutputs);
  },
});
