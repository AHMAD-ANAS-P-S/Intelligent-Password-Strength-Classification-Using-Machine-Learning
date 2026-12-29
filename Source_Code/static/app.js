(() => {
  const passwordInput = document.getElementById("passwordInput");
  const toggleVisibility = document.getElementById("toggleVisibility");
  const eyeOpenIcon = document.getElementById("eyeOpenIcon");
  const eyeClosedIcon = document.getElementById("eyeClosedIcon");
  const clearBtn = document.getElementById("clearBtn");
  const modelSelect = document.getElementById("modelSelect");

  const meterBar = document.getElementById("meterBar");
  const strengthBadge = document.getElementById("strengthBadge");
  const entropyMeta = document.getElementById("entropyMeta");
  const singleError = document.getElementById("singleError");
  const singleResults = document.getElementById("singleResults");

  const probWeakBar = document.getElementById("probWeakBar");
  const probMediumBar = document.getElementById("probMediumBar");
  const probStrongBar = document.getElementById("probStrongBar");
  const probWeakVal = document.getElementById("probWeakVal");
  const probMediumVal = document.getElementById("probMediumVal");
  const probStrongVal = document.getElementById("probStrongVal");

  const featLength = document.getElementById("featLength");
  const featUpper = document.getElementById("featUpper");
  const featLower = document.getElementById("featLower");
  const featDigit = document.getElementById("featDigit");
  const featSpecial = document.getElementById("featSpecial");
  const tipsList = document.getElementById("tipsList");

  const auditForm = document.getElementById("auditForm");
  const csvFileInput = document.getElementById("csvFileInput");
  const dropZone = document.getElementById("dropZone");
  const fileLabel = document.getElementById("fileLabel");
  const runAuditBtn = document.getElementById("runAuditBtn");
  const downloadCsvBtn = document.getElementById("downloadCsvBtn");
  const auditError = document.getElementById("auditError");
  const auditResults = document.getElementById("auditResults");
  const auditTableBody = document.getElementById("auditTableBody");
  const auditMeta = document.getElementById("auditMeta");
  const previewNotice = document.getElementById("previewNotice");

  const kpiTotal = document.getElementById("kpiTotal");
  const kpiWeak = document.getElementById("kpiWeak");
  const kpiMedium = document.getElementById("kpiMedium");
  const kpiStrong = document.getElementById("kpiStrong");

  let debounceTimer = null;
  let lastAuditRows = [];
  let lastAuditCsv = "";
  let lastDownloadName = "password_audit_results.csv";
  let activeFilter = "ALL";
  let requestSeq = 0;

  function setBadge(label) {
    strengthBadge.className = "badge";
    if (label === "Weak") {
      strengthBadge.classList.add("badge-weak");
      meterBar.style.backgroundColor = "#e74c3c";
      meterBar.style.width = "33%";
    } else if (label === "Medium") {
      strengthBadge.classList.add("badge-medium");
      meterBar.style.backgroundColor = "#f59e0b";
      meterBar.style.width = "67%";
    } else if (label === "Strong") {
      strengthBadge.classList.add("badge-strong");
      meterBar.style.backgroundColor = "#22c55e";
      meterBar.style.width = "100%";
    } else {
      strengthBadge.classList.add("badge-idle");
      meterBar.style.backgroundColor = "#cbd5e1";
      meterBar.style.width = "0%";
    }
    strengthBadge.textContent = label || "Waiting for input";
  }

  function resetSingleView() {
    setBadge(null);
    entropyMeta.textContent = "—";
    singleError.hidden = true;
    singleResults.hidden = true;
    clearBtn.hidden = true;
  }

  function formatPct(p) {
    return `${(Number(p || 0) * 100).toFixed(1)}%`;
  }

  async function evaluateCurrentPassword() {
    const val = passwordInput.value;
    if (!val) {
      resetSingleView();
      return;
    }
    clearBtn.hidden = false;
    singleError.hidden = true;

    const seq = ++requestSeq;
    try {
      const resp = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password: val, model: modelSelect.value }),
      });
      const data = await resp.json();
      if (seq !== requestSeq) return; // drop stale response

      if (!resp.ok) {
        singleError.textContent = data.error || "Unable to evaluate input.";
        singleError.hidden = false;
        singleResults.hidden = true;
        return;
      }

      setBadge(data.strength);
      entropyMeta.textContent = `${data.total_entropy_bits.toFixed(1)} bits est. entropy · ${data.char_class_count}/4 classes`;

      const pw = data.probabilities.Weak || 0;
      const pm = data.probabilities.Medium || 0;
      const ps = data.probabilities.Strong || 0;

      probWeakBar.style.width = `${(pw * 100).toFixed(1)}%`;
      probMediumBar.style.width = `${(pm * 100).toFixed(1)}%`;
      probStrongBar.style.width = `${(ps * 100).toFixed(1)}%`;
      probWeakVal.textContent = formatPct(pw);
      probMediumVal.textContent = formatPct(pm);
      probStrongVal.textContent = formatPct(ps);

      featLength.textContent = data.features.length;
      featUpper.textContent = data.features.uppercase;
      featLower.textContent = data.features.lowercase;
      featDigit.textContent = data.features.digit;
      featSpecial.textContent = data.features.special;

      tipsList.innerHTML = "";
      for (const tip of data.tips) {
        const li = document.createElement("li");
        li.textContent = tip;
        tipsList.appendChild(li);
      }

      singleResults.hidden = false;
    } catch (_err) {
      if (seq !== requestSeq) return;
      singleError.textContent = "Network error while checking password.";
      singleError.hidden = false;
    }
  }

  toggleVisibility.addEventListener("click", () => {
    const showing = passwordInput.type === "text";
    passwordInput.type = showing ? "password" : "text";
    eyeOpenIcon.toggleAttribute("hidden", !showing);
    eyeClosedIcon.toggleAttribute("hidden", showing);
    toggleVisibility.setAttribute("aria-pressed", String(!showing));
    toggleVisibility.setAttribute("aria-label", showing ? "Show password" : "Hide password");
    passwordInput.focus();
  });

  passwordInput.addEventListener("input", () => {
    clearTimeout(debounceTimer);
    if (!passwordInput.value) {
      resetSingleView();
      return;
    }
    debounceTimer = setTimeout(evaluateCurrentPassword, 90);
  });

  modelSelect.addEventListener("change", () => {
    if (passwordInput.value) {
      evaluateCurrentPassword();
    }
  });

  clearBtn.addEventListener("click", () => {
    passwordInput.value = "";
    resetSingleView();
    passwordInput.focus();
  });

  // Batch CSV audit
  function updateSelectedFileLabel() {
    const f = csvFileInput.files && csvFileInput.files[0];
    if (f) {
      fileLabel.textContent = `${f.name} (${(f.size / 1024).toFixed(1)} KB)`;
      runAuditBtn.disabled = false;
    } else {
      fileLabel.textContent = "Drop CSV here or click to browse";
      runAuditBtn.disabled = true;
    }
  }

  csvFileInput.addEventListener("change", updateSelectedFileLabel);

  ["dragenter", "dragover"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
    });
  });

  dropZone.addEventListener("drop", (e) => {
    const files = e.dataTransfer && e.dataTransfer.files;
    if (files && files.length > 0) {
      csvFileInput.files = files;
      updateSelectedFileLabel();
    }
  });

  function badgeClass(strength) {
    if (strength === "Weak") return "badge badge-weak";
    if (strength === "Medium") return "badge badge-medium";
    return "badge badge-strong";
  }

  function renderAuditTable() {
    auditTableBody.innerHTML = "";
    const filtered = activeFilter === "ALL"
      ? lastAuditRows
      : lastAuditRows.filter((r) => r.strength === activeFilter);

    if (filtered.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 7;
      td.className = "muted";
      td.textContent = "No rows match this filter.";
      tr.appendChild(td);
      auditTableBody.appendChild(tr);
      return;
    }

    for (const r of filtered) {
      const tr = document.createElement("tr");

      const tdNum = document.createElement("td");
      tdNum.textContent = r.row_number;

      const tdMask = document.createElement("td");
      tdMask.className = "mono";
      tdMask.textContent = r.masked_password;

      const tdStr = document.createElement("td");
      const span = document.createElement("span");
      span.className = badgeClass(r.strength);
      span.textContent = r.strength;
      tdStr.appendChild(span);

      const tdLen = document.createElement("td");
      tdLen.className = "mono";
      tdLen.textContent = r.features.length;

      const tdMix = document.createElement("td");
      tdMix.className = "mono";
      tdMix.textContent = `${r.features.uppercase}/${r.features.lowercase}/${r.features.digit}/${r.features.special}`;

      const tdProbs = document.createElement("td");
      tdProbs.className = "mono";
      tdProbs.textContent = `${formatPct(r.probabilities.Weak)} / ${formatPct(r.probabilities.Medium)} / ${formatPct(r.probabilities.Strong)}`;

      const tdTip = document.createElement("td");
      tdTip.textContent = (r.tips && r.tips[0]) || "";

      tr.append(tdNum, tdMask, tdStr, tdLen, tdMix, tdProbs, tdTip);
      auditTableBody.appendChild(tr);
    }
  }

  document.querySelectorAll(".filter-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeFilter = btn.dataset.filter;
      renderAuditTable();
    });
  });

  auditForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = csvFileInput.files && csvFileInput.files[0];
    if (!f) return;

    auditError.hidden = true;
    runAuditBtn.disabled = true;
    runAuditBtn.textContent = "Auditing...";

    try {
      const formData = new FormData();
      formData.append("file", f);
      formData.append("model", modelSelect.value);

      const resp = await fetch("/api/audit", {
        method: "POST",
        body: formData,
      });
      const data = await resp.json();

      if (!resp.ok) {
        auditError.textContent = data.error || "Audit failed.";
        auditError.hidden = false;
        auditResults.hidden = true;
        downloadCsvBtn.hidden = true;
        return;
      }

      const s = data.summary;
      kpiTotal.textContent = s.total_audited.toLocaleString();
      kpiWeak.textContent = `${s.counts.Weak} (${s.percentages.Weak}%)`;
      kpiMedium.textContent = `${s.counts.Medium} (${s.percentages.Medium}%)`;
      kpiStrong.textContent = `${s.counts.Strong} (${s.percentages.Strong}%)`;

      auditMeta.textContent =
        `Model: ${s.model_name} · Encoding: ${s.encoding_used} · ` +
        `Bad lines skipped: ${s.bad_lines_skipped} · Empty rows skipped: ${s.empty_rows_skipped}`;

      lastAuditRows = data.rows || [];
      lastAuditCsv = data.csv_content || "";
      lastDownloadName = data.download_filename || "password_audit_results.csv";

      if (s.preview_truncated) {
        previewNotice.textContent = `Showing first ${lastAuditRows.length} rows. Download the audited CSV for all ${s.total_audited} masked rows.`;
        previewNotice.hidden = false;
      } else {
        previewNotice.hidden = true;
      }

      activeFilter = "ALL";
      document.querySelectorAll(".filter-pill").forEach((b) => {
        b.classList.toggle("active", b.dataset.filter === "ALL");
      });
      renderAuditTable();

      downloadCsvBtn.hidden = !lastAuditCsv;
      auditResults.hidden = false;
    } catch (_err) {
      auditError.textContent = "Network error while auditing CSV.";
      auditError.hidden = false;
    } finally {
      runAuditBtn.disabled = false;
      runAuditBtn.textContent = "Run Masked Audit";
    }
  });

  downloadCsvBtn.addEventListener("click", () => {
    if (!lastAuditCsv) return;
    const blob = new Blob([lastAuditCsv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = lastDownloadName;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  });
})();
