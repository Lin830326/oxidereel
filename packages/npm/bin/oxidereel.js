#!/usr/bin/env node
"use strict";

const { spawn } = require("child_process");
const { ensureBinary } = require("../lib/index.js");

(async () => {
  try {
    const binPath = await ensureBinary();
    const child = spawn(binPath, process.argv.slice(2), {
      stdio: "inherit",
      windowsHide: false,
    });
    child.on("error", (err) => {
      process.stderr.write(`[oxidereel] Failed to launch binary: ${err.message}\n`);
      process.exit(1);
    });
    child.on("exit", (code, signal) => {
      if (signal) {
        process.kill(process.pid, signal);
      } else {
        process.exit(code == null ? 1 : code);
      }
    });
  } catch (err) {
    process.stderr.write(`[oxidereel] ${err.message}\n`);
    process.exit(1);
  }
})();
