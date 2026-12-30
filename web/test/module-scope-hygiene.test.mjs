import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { parseAst } from "rollup/parseAst";

const SRC_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../src");

const KNOWN_GLOBALS = new Set([
  "Array",
  "ArrayBuffer",
  "Atomics",
  "BigInt",
  "BigInt64Array",
  "BigUint64Array",
  "Blob",
  "Boolean",
  "BroadcastChannel",
  "ByteLengthQueuingStrategy",
  "Cache",
  "Caches",
  "CloseEvent",
  "CompressionStream",
  "CountQueuingStrategy",
  "Crypto",
  "CustomEvent",
  "DOMException",
  "DataView",
  "Date",
  "DecompressionStream",
  "Error",
  "ErrorEvent",
  "EvalError",
  "Event",
  "EventTarget",
  "FetchEvent",
  "File",
  "FileReaderSync",
  "Float32Array",
  "Float64Array",
  "FormData",
  "Function",
  "GPUBufferUsage",
  "GPUMapMode",
  "GPUShaderStage",
  "GPUTextureUsage",
  "Headers",
  "Infinity",
  "Int16Array",
  "Int32Array",
  "Int8Array",
  "Intl",
  "JSON",
  "Map",
  "Math",
  "MessageChannel",
  "MessageEvent",
  "MessagePort",
  "NaN",
  "Number",
  "Object",
  "OffscreenCanvas",
  "Promise",
  "Proxy",
  "RangeError",
  "ReadableStream",
  "ReferenceError",
  "Reflect",
  "RegExp",
  "Request",
  "Response",
  "Set",
  "SharedArrayBuffer",
  "String",
  "Symbol",
  "SyntaxError",
  "TextDecoder",
  "TextEncoder",
  "TransformStream",
  "TypeError",
  "URIError",
  "URL",
  "URLSearchParams",
  "Uint16Array",
  "Uint32Array",
  "Uint8Array",
  "Uint8ClampedArray",
  "WeakMap",
  "WeakSet",
  "WebAssembly",
  "WebSocket",
  "Worker",
  "WritableStream",
  "XMLHttpRequest",
  "abort",
  "atob",
  "btoa",
  "caches",
  "clearInterval",
  "clearTimeout",
  "console",
  "crypto",
  "decodeURI",
  "decodeURIComponent",
  "document",
  "encodeURI",
  "encodeURIComponent",
  "eval",
  "fetch",
  "globalThis",
  "isFinite",
  "isNaN",
  "location",
  "navigator",
  "parseFloat",
  "parseInt",
  "performance",
  "postMessage",
  "queueMicrotask",
  "self",
  "setInterval",
  "setTimeout",
  "structuredClone",
  "undefined",
  "window",
]);

function collectPatternIds(pat, out) {
  if (!pat) return;
  if (pat.type === "Identifier") out.push(pat);
  else if (pat.type === "AssignmentPattern") collectPatternIds(pat.left, out);
  else if (pat.type === "RestElement") collectPatternIds(pat.argument, out);
  else if (pat.type === "ArrayPattern") pat.elements.forEach((e) => collectPatternIds(e, out));
  else if (pat.type === "ObjectPattern") {
    pat.properties.forEach((p) =>
      collectPatternIds(p.type === "RestElement" ? p.argument : p.value, out),
    );
  }
}

function lineOf(src, pos) {
  let line = 1;
  for (let i = 0; i < pos; i++) {
    if (src.charCodeAt(i) === 10) line++;
  }
  return line;
}

function analyzeModule(filePath) {
  const src = fs.readFileSync(filePath, "utf8");
  const ast = parseAst(src);
  const imports = new Set();
  const topDecls = new Set();

  const collectHoisted = (node, target) => {
    if (!node || typeof node !== "object") return;
    if ((node.type === "FunctionDeclaration" || node.type === "ClassDeclaration") && node.id) {
      target.add(node.id.name);
      return;
    }
    if (node.type === "VariableDeclaration") {
      const ids = [];
      node.declarations.forEach((d) => collectPatternIds(d.id, ids));
      ids.forEach((id) => target.add(id.name));
    }
  };

  for (const stmt of ast.body) {
    if (stmt.type === "ImportDeclaration") {
      for (const spec of stmt.specifiers) imports.add(spec.local.name);
    } else if (stmt.type === "ExportNamedDeclaration" && stmt.declaration) {
      collectHoisted(stmt.declaration, topDecls);
    } else {
      collectHoisted(stmt, topDecls);
    }
  }

  const scopes = [new Set([...imports, ...topDecls])];
  const shadows = [];
  const undeclared = [];

  const isDeclared = (name) => {
    if (KNOWN_GLOBALS.has(name) || name === "arguments") return true;
    for (let i = scopes.length - 1; i >= 0; i--) {
      if (scopes[i].has(name)) return true;
    }
    return false;
  };

  const visit = (node, parent, key) => {
    if (!node || typeof node !== "object") return;
    if (Array.isArray(node)) {
      node.forEach((n) => visit(n, parent, key));
      return;
    }
    if (node.type === "MetaProperty") return;
    if (node.type === "BlockStatement" || node.type === "SwitchStatement") {
      const scope = new Set();
      const body =
        node.type === "BlockStatement" ? node.body : node.cases.flatMap((c) => c.consequent);
      for (const st of body) collectHoisted(st, scope);
      scopes.push(scope);
      for (const k of Object.keys(node)) {
        if (k !== "type" && k !== "start" && k !== "end") visit(node[k], node, k);
      }
      scopes.pop();
      return;
    }
    if (
      node.type === "FunctionDeclaration" ||
      node.type === "FunctionExpression" ||
      node.type === "ArrowFunctionExpression"
    ) {
      const scope = new Set();
      if (node.id && node.type === "FunctionExpression") scope.add(node.id.name);
      const pids = [];
      node.params.forEach((p) => collectPatternIds(p, pids));
      pids.forEach((id) => {
        scope.add(id.name);
        if (imports.has(id.name)) {
          shadows.push(`${id.name} (param) @ L${lineOf(src, id.start)}`);
        }
      });
      if (node.body.type === "BlockStatement") {
        for (const st of node.body.body) collectHoisted(st, scope);
      }
      scopes.push(scope);
      visit(node.params, node, "params");
      visit(node.body, node, "body");
      scopes.pop();
      return;
    }
    if (
      node.type === "ForStatement" ||
      node.type === "ForInStatement" ||
      node.type === "ForOfStatement"
    ) {
      const scope = new Set();
      if (node.init?.type === "VariableDeclaration") collectHoisted(node.init, scope);
      if (node.left?.type === "VariableDeclaration") collectHoisted(node.left, scope);
      scopes.push(scope);
      for (const k of Object.keys(node)) {
        if (k !== "type" && k !== "start" && k !== "end") visit(node[k], node, k);
      }
      scopes.pop();
      return;
    }
    if (node.type === "CatchClause") {
      const scope = new Set();
      if (node.param) {
        const ids = [];
        collectPatternIds(node.param, ids);
        ids.forEach((i) => scope.add(i.name));
      }
      scopes.push(scope);
      visit(node.body, node, "body");
      scopes.pop();
      return;
    }
    if (node.type === "VariableDeclarator" && scopes.length > 1) {
      const ids = [];
      collectPatternIds(node.id, ids);
      for (const id of ids) {
        if (imports.has(id.name)) {
          shadows.push(`${id.name} (var) @ L${lineOf(src, id.start)}`);
        }
      }
      visit(node.init, node, "init");
      return;
    }
    if (node.type === "Identifier") {
      if (
        (parent?.type === "MemberExpression" && key === "property" && !parent.computed) ||
        (parent?.type === "Property" && key === "key" && !parent.computed) ||
        (parent?.type === "MethodDefinition" && key === "key" && !parent.computed) ||
        (parent?.type === "PropertyDefinition" && key === "key" && !parent.computed) ||
        parent?.type === "ImportSpecifier" ||
        parent?.type === "ImportDefaultSpecifier" ||
        parent?.type === "ImportNamespaceSpecifier" ||
        parent?.type === "ExportSpecifier" ||
        (parent?.type === "LabeledStatement" && key === "label") ||
        (parent?.type === "BreakStatement" && key === "label") ||
        (parent?.type === "ContinueStatement" && key === "label") ||
        (parent?.type === "FunctionDeclaration" && key === "id") ||
        (parent?.type === "FunctionExpression" && key === "id") ||
        (parent?.type === "ClassDeclaration" && key === "id") ||
        (parent?.type === "ClassExpression" && key === "id") ||
        (parent?.type === "VariableDeclarator" && key === "id") ||
        (parent?.type === "AssignmentPattern" && key === "left") ||
        (parent?.type === "RestElement" && key === "argument") ||
        parent?.type === "ArrayPattern" ||
        parent?.type === "ObjectPattern" ||
        (parent?.type === "Property" && parent.shorthand && key === "key") ||
        key === "params"
      ) {
        return;
      }
      if (!isDeclared(node.name)) {
        undeclared.push(`${node.name} @ L${lineOf(src, node.start)}`);
      }
      return;
    }
    if (node.type === "ImportDeclaration" || node.type === "ExportAllDeclaration") return;
    if (node.type === "ExportNamedDeclaration" && !node.declaration) return;
    if (node.type === "ObjectPattern") {
      for (const p of node.properties) {
        if (p.type === "Property" && p.value?.type === "AssignmentPattern") {
          visit(p.value.right, p.value, "right");
        }
      }
      return;
    }
    if (node.type === "ArrayPattern") {
      for (const e of node.elements) {
        if (e?.type === "AssignmentPattern") visit(e.right, e, "right");
      }
      return;
    }
    if (node.type === "AssignmentPattern") {
      visit(node.right, node, "right");
      return;
    }
    for (const k of Object.keys(node)) {
      if (k === "type" || k === "start" || k === "end") continue;
      visit(node[k], node, k);
    }
  };

  visit(ast, null, null);
  return { shadows, undeclared };
}

test("worker ES modules have zero local declarations shadowing module imports and zero undeclared identifiers", () => {
  const workerDir = path.join(SRC_ROOT, "worker");
  const jitDir = path.join(workerDir, "jit");
  const workerFiles = [
    ...fs
      .readdirSync(workerDir)
      .filter((f) => f.endsWith(".js"))
      .map((f) => path.join(workerDir, f)),
    ...fs
      .readdirSync(jitDir)
      .filter((f) => f.endsWith(".js"))
      .map((f) => path.join(jitDir, f)),
    path.join(SRC_ROOT, "kirito-compiler-worker.js"),
  ];
  assert.ok(workerFiles.length > 0);
  for (const file of workerFiles) {
    const rel = path.relative(SRC_ROOT, file);
    const { shadows, undeclared } = analyzeModule(file);
    assert.deepEqual(shadows, [], `${rel} shadows imported bindings: ${shadows.join(", ")}`);
    assert.deepEqual(undeclared, [], `${rel} has undeclared identifiers: ${undeclared.join(", ")}`);
  }
});

test("snapshot ES modules have zero local declarations shadowing module imports and zero undeclared identifiers", () => {
  const snapDir = path.join(SRC_ROOT, "snapshot");
  const snapFiles = fs
    .readdirSync(snapDir)
    .filter((f) => f.endsWith(".js"))
    .map((f) => path.join(snapDir, f));
  assert.ok(snapFiles.length > 0);
  for (const file of snapFiles) {
    const rel = path.relative(SRC_ROOT, file);
    const { shadows, undeclared } = analyzeModule(file);
    assert.deepEqual(shadows, [], `${rel} shadows imported bindings: ${shadows.join(", ")}`);
    assert.deepEqual(undeclared, [], `${rel} has undeclared identifiers: ${undeclared.join(", ")}`);
  }
});

test("webgpu ES modules have zero undeclared identifiers", () => {
  const webgpuFiles = fs
    .readdirSync(SRC_ROOT)
    .filter((f) => f.startsWith("webgpu-") && f.endsWith(".js"))
    .map((f) => path.join(SRC_ROOT, f));
  assert.ok(webgpuFiles.length > 0);
  for (const file of webgpuFiles) {
    const rel = path.relative(SRC_ROOT, file);
    const { undeclared } = analyzeModule(file);
    assert.deepEqual(undeclared, [], `${rel} has undeclared identifiers: ${undeclared.join(", ")}`);
  }
});
