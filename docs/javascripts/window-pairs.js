// SPDX-License-Identifier: GPL-3.0-only
// The build draws every window pair in Figure 1. The menu shows one at a time.
(() => {
  const menu = document.getElementById("window-pair");
  const pairs = document.querySelectorAll("[data-pair]");
  const show = () => pairs.forEach(pair => { pair.hidden = pair.dataset.pair !== menu.value; });
  menu.addEventListener("change", show);
  show(); // Browsers can restore an earlier choice on reload.
})();
