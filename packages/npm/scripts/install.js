"use strict";

const { ensureBinary } = require("../lib/index.js");

if (process.env.OXIDEREEL_SKIP_DOWNLOAD === "1") {
  process.exit(0);
}

ensureBinary().catch((err) => {
  // Non-fatal during install so offline or custom-binary environments still succeed;
  // first CLI invocation will retry or report clearly.
  process.stderr.write(
    `[oxidereel] Postinstall prefetch skipped (${err.message}). Will download on first run.\n`
  );
});
