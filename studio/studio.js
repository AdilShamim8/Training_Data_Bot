/* Training Data Studio — vanilla JS, no dependencies, local-first.
   Your data files are read with a browser FileReader and never leave the page. */
(function () {
  "use strict";

  var state = {
    data: window.STUDIO_DEMO || null,
    isDemo: true,
    records: [],
    reviews: loadReviews(),
    selectedRecord: null,
    reviewIndex: 0,
  };

  // ------------------------------------------------------------ utilities
  function $(id) { return document.getElementById(id); }
  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) { node.className = className; }
    if (text !== undefined) { node.textContent = text; }
    return node;
  }
  function loadReviews() {
    try { return JSON.parse(localStorage.getItem("studio-reviews") || "[]"); }
    catch (e) { return []; }
  }
  function saveReviews() {
    localStorage.setItem("studio-reviews", JSON.stringify(state.reviews));
  }
  function recordText(record) {
    return [record.prompt, record.completion, record.instruction, record.output_text,
            record.chosen, record.rejected,
            (record.messages || []).map(function (m) { return m.content; }).join(" ")].join(" ");
  }
  function countBy(items, keyFn) {
    return items.reduce(function (acc, item) {
      var key = keyFn(item);
      acc[key] = (acc[key] || 0) + 1;
      return acc;
    }, {});
  }
  function download(filename, text) {
    var blob = new Blob([text], { type: "application/octet-stream" });
    var link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  // ------------------------------------------------------------ data source
  function activateData(data, isDemo, note) {
    state.data = data;
    state.isDemo = isDemo;
    state.records = data.records || [];
    var indicator = $("source-indicator");
    indicator.textContent = isDemo ? "SYNTHETIC DEMO" : "YOUR DATA (local only)";
    indicator.className = "badge " + (isDemo ? "demo" : "user");
    $("source-note").textContent = note || "";
    renderAll();
  }

  $("file-picker").addEventListener("change", function (event) {
    var file = event.target.files[0];
    if (!file) { return; }
    var reader = new FileReader();
    reader.onload = function () {
      var records = [];
      var lines = String(reader.result).split("\n");
      for (var i = 0; i < lines.length; i++) {
        var line = lines[i].trim();
        if (!line) { continue; }
        var payload = JSON.parse(line); // user files are the CLI records.jsonl format
        if (payload.kind !== "record") { throw new Error("expected kind=record lines (export via the CLI or quickstart)"); }
        records.push(payload.data);
      }
      activateData(
        { records: records, quality_report: null, pipeline_report: null, split_audit: null, experiments: {} },
        false,
        file.name + " — " + records.length + " records, parsed locally"
      );
    };
    reader.readAsText(file);
  });

  // ------------------------------------------------------------ tabs
  var tabs = Array.prototype.slice.call(document.querySelectorAll(".tab"));
  tabs.forEach(function (tab) {
    tab.addEventListener("click", function () {
      selectView(tab.dataset.view);
      tab.focus();
    });
    // ARIA tablist keyboard pattern: arrows move between tabs,
    // Home/End jump to the first/last, Tab itself leaves the list
    tab.addEventListener("keydown", function (event) {
      var index = tabs.indexOf(event.currentTarget);
      var target = null;
      if (event.key === "ArrowRight") { target = (index + 1) % tabs.length; }
      else if (event.key === "ArrowLeft") { target = (index - 1 + tabs.length) % tabs.length; }
      else if (event.key === "Home") { target = 0; }
      else if (event.key === "End") { target = tabs.length - 1; }
      if (target !== null) {
        event.preventDefault();
        tabs[target].focus();
        selectView(tabs[target].dataset.view);
      }
    });
  });
  function selectView(name) {
    tabs.forEach(function (tab) {
      var selected = tab.dataset.view === name;
      tab.setAttribute("aria-selected", selected ? "true" : "false");
      tab.tabIndex = selected ? 0 : -1; // roving tabindex
    });
    document.querySelectorAll(".view").forEach(function (view) {
      view.hidden = view.id !== "view-" + name;
    });
  }

  // ------------------------------------------------------------ pipeline builder
  function renderPipeline() {
    ["cfg-min-chars", "cfg-max-per-doc", "cfg-threshold", "cfg-seed", "cfg-language"].forEach(function (id) {
      $(id).addEventListener("input", updateCliPreview);
    });
    updateCliPreview();

    var report = state.data.pipeline_report;
    var tbody = $("stage-report-table").querySelector("tbody");
    tbody.textContent = "";
    if (!report) {
      tbody.appendChild(el("tr", "", "")).appendChild(el("td", "hint", "No pipeline report in the loaded data (user files carry records only)."));
      $("ledger-table").querySelector("tbody").textContent = "";
      return;
    }
    report.stages.forEach(function (stage) {
      var row = el("tr");
      row.appendChild(el("td", "", stage.stage));
      row.appendChild(el("td", "", String(stage.kept)));
      row.appendChild(el("td", "", String(stage.removed)));
      row.appendChild(el("td", "hint", JSON.stringify(stage.stats || {}).slice(0, 90)));
      tbody.appendChild(row);
    });
    var ledger = $("ledger-table").querySelector("tbody");
    ledger.textContent = "";
    var reasons = report.removals_by_reason || {};
    var keys = Object.keys(reasons);
    if (!keys.length) {
      ledger.appendChild(el("tr")).appendChild(el("td", "hint", "No removals recorded."));
    }
    keys.forEach(function (reason) {
      var row = el("tr");
      row.appendChild(el("td", "", reason));
      row.appendChild(el("td", "", String(reasons[reason])));
      ledger.appendChild(row);
    });
  }
  function updateCliPreview() {
    var language = $("cfg-language").value;
    var lines = [
      "training-data-bot ingest <sources> --out documents.jsonl",
      "training-data-bot clean --in-path documents.jsonl --out cleaned.jsonl --min-chars " + $("cfg-min-chars").value +
        (language ? " --allowed-language " + language : ""),
      "training-data-bot deduplicate --in-path cleaned.jsonl --out deduped.jsonl --threshold " + $("cfg-threshold").value,
      "training-data-bot generate --in-path deduped.jsonl --out records.jsonl --max-per-doc " + $("cfg-max-per-doc").value,
      "training-data-bot evaluate --in-path records.jsonl --report quality.json",
      "training-data-bot split --in-path records.jsonl --seed " + $("cfg-seed").value,
      "training-data-bot export --in-path records.jsonl --out-dir exports/",
    ];
    $("cli-preview").textContent = lines.join("\n");
  }

  // ------------------------------------------------------------ explorer
  function renderExplorer() {
    var families = Object.keys(countBy(state.records, function (r) { return r.task_family; })).sort();
    var languages = Object.keys(countBy(state.records, function (r) { return r.language || "unknown"; })).sort();
    var splits = Object.keys(countBy(state.records, function (r) { return r.split || "unassigned"; })).sort();
    fillSelect("filter-family", families);
    fillSelect("filter-language", languages);
    fillSelect("filter-split", splits);
    ["filter-family", "filter-language", "filter-split", "filter-search"].forEach(function (id) {
      $(id).addEventListener("input", renderRecordTable);
    });
    renderRecordTable();
  }
  function fillSelect(id, values) {
    var select = $(id);
    var current = select.value;
    select.textContent = "";
    select.appendChild(new Option(id.includes("family") ? "all families" : id.includes("language") ? "all languages" : "all splits", ""));
    values.forEach(function (value) { select.appendChild(new Option(value, value)); });
    select.value = current;
  }
  function filteredRecords() {
    var family = $("filter-family").value;
    var language = $("filter-language").value;
    var split = $("filter-split").value;
    var search = $("filter-search").value.toLowerCase();
    return state.records.filter(function (record) {
      if (family && record.task_family !== family) { return false; }
      if (language && (record.language || "unknown") !== language) { return false; }
      if (split && (record.split || "unassigned") !== split) { return false; }
      if (search && recordText(record).toLowerCase().indexOf(search) === -1) { return false; }
      return true;
    });
  }
  function renderRecordTable() {
    var tbody = $("record-table").querySelector("tbody");
    tbody.textContent = "";
    var records = filteredRecords();
    records.slice(0, 200).forEach(function (record) {
      var row = el("tr");
      row.appendChild(el("td", "", record.record_id.slice(0, 16) + "…"));
      row.appendChild(el("td", "", record.task_family));
      row.appendChild(el("td", "", record.language || "?"));
      row.appendChild(el("td", "", record.split || "-"));
      row.addEventListener("click", function () { showRecordDetail(record, row); });
      tbody.appendChild(row);
    });
    $("explorer-count").textContent = records.length + " of " + state.records.length + " records shown" +
      (records.length > 200 ? " (first 200)" : "");
  }
  function showRecordDetail(record, row) {
    document.querySelectorAll("#record-table tbody tr").forEach(function (r) { r.classList.remove("selected"); });
    if (row) { row.classList.add("selected"); }
    state.selectedRecord = record;
    var panel = $("record-detail");
    panel.textContent = "";
    panel.appendChild(el("h3", "", "Record detail"));
    var list = el("dl", "kv");
    function add(term, value) {
      list.appendChild(el("dt", "", term));
      list.appendChild(el("dd", "", value === null || value === undefined || value === "" ? "—" : String(value)));
    }
    add("record_id", record.record_id);
    add("family", record.task_family);
    add("language", record.language);
    add("split", record.split);
    add("generator", record.generator);
    add("synthetic", record.synthetic);
    add("preference_source", record.preference_source);
    add("prompt", record.prompt || record.instruction);
    add("completion", record.completion || record.output_text);
    if (record.chosen || record.rejected) { add("chosen", record.chosen); add("rejected", record.rejected); }
    (record.messages || []).forEach(function (message) { add(message.role, message.content); });
    panel.appendChild(list);
    if (record.evidence_quotes && record.evidence_quotes.length) {
      panel.appendChild(el("h4", "", "Evidence quotes (verbatim source)"));
      record.evidence_quotes.forEach(function (quote) {
        panel.appendChild(el("blockquote", "evidence", quote));
      });
    }
  }

  // ------------------------------------------------------------ quality dashboard
  function bar(label, value, max, valueText, cls) {
    var row = el("div", "bar-row");
    row.appendChild(el("span", "", label));
    var track = el("div", "bar-track");
    var fill = el("div", "bar-fill" + (cls ? " " + cls : ""));
    fill.style.width = Math.max(0, Math.min(100, (value / max) * 100)) + "%";
    track.appendChild(fill);
    row.appendChild(track);
    row.appendChild(el("span", "bar-value", valueText));
    return row;
  }
  function renderQuality() {
    var chart = $("quality-chart");
    chart.textContent = "";
    var quality = state.data.quality_report;
    if (!quality || !quality.dimensions) {
      chart.appendChild(el("p", "hint", "Quality report available for the demo dataset; user-loaded files carry their own quality fields per record."));
      $("duplicate-share").textContent = "";
      $("rejection-reasons").textContent = "";
      return;
    }
    Object.keys(quality.dimensions).sort().forEach(function (name) {
      var stats = quality.dimensions[name];
      chart.appendChild(bar(name, stats.mean, 1, stats.mean.toFixed(2)));
    });
    $("duplicate-share").textContent = "Duplicate share: " + (quality.duplicate_share !== undefined ? (quality.duplicate_share * 100).toFixed(1) + "%" : "n/a");

    var dist = $("quality-dist");
    dist.textContent = "";
    ["groundedness", "linguistic_quality", "provenance_completeness"].forEach(function (name) {
      var stats = quality.dimensions[name];
      if (!stats) { return; }
      dist.appendChild(bar(name + " (p05–p95)", stats.p95, 1, stats.p05 + "–" + stats.p95));
    });

    var rejections = $("rejection-reasons");
    rejections.textContent = "";
    rejections.appendChild(el("h4", "", "Removals by reason (last run)"));
    var reasons = (state.data.pipeline_report && state.data.pipeline_report.removals_by_reason) || {};
    var keys = Object.keys(reasons);
    if (!keys.length) { rejections.appendChild(el("p", "hint", "None recorded.")); }
    keys.forEach(function (reason) {
      rejections.appendChild(bar(reason, reasons[reason], Math.max.apply(null, keys.map(function (k) { return reasons[k]; })), String(reasons[reason]), "warn"));
    });
  }

  // ------------------------------------------------------------ human review
  function reviewQueue() {
    // deterministic stratified sample: first record of each family, then more
    var byFamily = {};
    state.records.forEach(function (record) {
      (byFamily[record.task_family] = byFamily[record.task_family] || []).push(record);
    });
    var queue = [];
    var maxLen = Math.max.apply(null, Object.keys(byFamily).map(function (k) { return byFamily[k].length; }));
    for (var i = 0; i < maxLen; i++) {
      Object.keys(byFamily).sort().forEach(function (family) {
        if (byFamily[family][i]) { queue.push(byFamily[family][i]); }
      });
    }
    return queue;
  }
  function renderReview() {
    var queue = reviewQueue();
    if (!queue.length) { $("review-record").textContent = "No records loaded."; return; }
    var record = queue[state.reviewIndex % queue.length];
    state.selectedRecord = record;
    var panel = $("review-record");
    panel.textContent = "";
    panel.appendChild(el("p", "hint", "Record " + (state.reviewIndex % queue.length + 1) + " of " + queue.length + " (stratified) — " + record.record_id));
    var list = el("dl", "kv");
    function add(term, value) { list.appendChild(el("dt", "", term)); list.appendChild(el("dd", "", value === undefined || value === null || value === "" ? "—" : String(value))); }
    add("family", record.task_family);
    add("language", record.language);
    add("prompt", record.prompt || record.instruction);
    add("completion", record.completion || record.output_text);
    (record.evidence_quotes || []).forEach(function (quote, i) { add("evidence " + (i + 1), quote); });
    panel.appendChild(list);

    var coverage = $("review-coverage");
    coverage.textContent = "";
    var reviewedIds = {};
    state.reviews.forEach(function (review) { reviewedIds[review.record_id] = true; });
    var reviewedCount = Object.keys(reviewedIds).length;
    coverage.appendChild(el("p", "", reviewedCount + " of " + state.records.length + " records reviewed (" +
      (state.records.length ? Math.round(100 * reviewedCount / state.records.length) : 0) + "% coverage)"));
    coverage.appendChild(el("p", "hint", "Records without review are unreviewed — coverage is stated, never implied. Export the log and load it with the annotation store to apply verdicts to the dataset."));
    var byAction = countBy(state.reviews, function (r) { return r.action; });
    Object.keys(byAction).sort().forEach(function (action) {
      coverage.appendChild(bar(action, byAction[action], state.reviews.length, String(byAction[action])));
    });
  }
  document.querySelectorAll("#view-review .review-actions .btn").forEach(function (button) {
    button.addEventListener("click", function () {
      var reviewer = $("reviewer-name").value.trim();
      if (!reviewer) { alert("Reviewer name is required — anonymous annotations are refused."); return; }
      if (!state.selectedRecord) { return; }
      state.reviews.push({
        record_id: state.selectedRecord.record_id,
        action: button.dataset.action,
        reviewer: reviewer,
        comment: $("review-comment").value,
        annotation_origin: "reviewer",
        timestamp: new Date().toISOString(),
      });
      saveReviews();
      state.reviewIndex += 1;
      renderReview();
    });
  });
  $("export-reviews").addEventListener("click", function () {
    var lines = state.reviews.map(function (review) { return JSON.stringify(review); });
    download("review-log.jsonl", lines.join("\n") + (lines.length ? "\n" : ""));
  });

  // ------------------------------------------------------------ preference annotation
  function preferenceRecords() {
    return state.records.filter(function (r) { return r.chosen && r.rejected; });
  }
  var prefIndex = 0;
  function renderPreference() {
    var pairs = preferenceRecords();
    var panel = $("preference-compare");
    panel.textContent = "";
    if (!pairs.length) {
      panel.appendChild(el("p", "hint", "No preference pairs in the loaded data."));
      $("preference-source-note").textContent = "";
      return;
    }
    var record = pairs[prefIndex % pairs.length];
    panel.appendChild(el("p", "hint", "Pair " + (prefIndex % pairs.length + 1) + " of " + pairs.length + " — " + record.record_id));
    panel.appendChild(el("p", "", "Prompt: " + (record.prompt || "(implicit)")));
    var pair = el("div", "pref-pair");
    var chosen = el("div", "pref-pane");
    chosen.appendChild(el("h4", "", "chosen (blue side = A)"));
    chosen.appendChild(el("p", "", record.chosen));
    var rejected = el("div", "pref-pane");
    rejected.appendChild(el("h4", "", "rejected (red side = B)"));
    rejected.appendChild(el("p", "", record.rejected));
    pair.appendChild(chosen);
    pair.appendChild(rejected);
    panel.appendChild(pair);
    state.selectedRecord = record;
    $("preference-source-note").textContent = "Existing label source: " + (record.preference_source || "unlabeled") +
      ". Your comparison is recorded as YOUR judgment (reviewer origin) — never merged into the existing label's meaning.";
  }
  $("prefer-chosen").addEventListener("click", function () { recordPreference("chosen"); });
  $("prefer-rejected").addEventListener("click", function () { recordPreference("rejected"); });
  function recordPreference(choice) {
    var reviewer = $("reviewer-name").value.trim();
    if (!reviewer) { alert("Reviewer name is required — anonymous annotations are refused."); return; }
    if (!state.selectedRecord) { return; }
    state.reviews.push({
      record_id: state.selectedRecord.record_id,
      action: "preference_comparison",
      reviewer: reviewer,
      comment: "human preference: " + choice,
      annotation_origin: "reviewer",
      chosen_side: choice,
      timestamp: new Date().toISOString(),
    });
    saveReviews();
    prefIndex += 1;
    renderPreference();
  }

  // ------------------------------------------------------------ lineage
  function renderLineage() {
    var stages = $("lineage-stages");
    stages.textContent = "";
    var report = state.data.pipeline_report;
    if (report) {
      report.stages.forEach(function (stage) {
        var item = el("li", "", stage.stage + " — kept " + stage.kept + ", removed " + stage.removed);
        stages.appendChild(item);
      });
    } else {
      stages.appendChild(el("li", "hint", "Stage history is part of the demo run report; user files carry per-record provenance."));
    }
    var panel = $("lineage-record");
    panel.textContent = "";
    var record = state.selectedRecord || state.records[0];
    if (!record) { panel.appendChild(el("p", "hint", "No records.")); return; }
    panel.appendChild(el("h4", "", "Record " + record.record_id));
    (record.source_ids || []).forEach(function (source) {
      panel.appendChild(el("p", "", "source: " + source));
    });
    (record.document_ids || []).forEach(function (document) {
      panel.appendChild(el("p", "", "document: " + document));
    });
    panel.appendChild(el("p", "hint", "generator: " + (record.generator || "unknown") + " | synthetic: " + record.synthetic));
    (record.evidence_quotes || []).forEach(function (quote) {
      panel.appendChild(el("blockquote", "evidence", quote));
    });
    panel.appendChild(el("p", "hint", "Select other records in the Dataset Explorer to trace them here."));
  }

  // ------------------------------------------------------------ split inspector
  function renderSplits() {
    var chart = $("split-chart");
    chart.textContent = "";
    var counts = countBy(state.records, function (r) { return r.split || "unassigned"; });
    var max = Math.max.apply(null, [1].concat(Object.keys(counts).map(function (k) { return counts[k]; })));
    Object.keys(counts).sort().forEach(function (split) {
      chart.appendChild(bar(split, counts[split], max, String(counts[split])));
    });
    var audit = state.data.split_audit;
    var verdict = $("audit-verdict");
    var details = $("audit-details");
    details.textContent = "";
    if (!audit) {
      verdict.textContent = "n/a";
      details.appendChild(el("p", "hint", "The demo run includes a cross-split audit; user files can be audited via the CLI (training-data-bot split writes split_audit-style checks)."));
      return;
    }
    verdict.textContent = audit.clean ? "CLEAN" : "VIOLATIONS FOUND";
    verdict.className = "badge " + (audit.clean ? "clean" : "dirty");
    details.appendChild(el("p", "", "identity violations: " + audit.identity_violation_count));
    details.appendChild(el("p", "", "source-group violations: " + audit.group_violation_count));
    details.appendChild(el("p", "", "8-gram overlap violations: " + audit.ngram_overlap_count));
    (audit.ngram_overlap_violations || []).slice(0, 5).forEach(function (violation) {
      details.appendChild(el("p", "hint", violation.split + ": " + (violation.examples || []).join(" / ")));
    });
  }

  // ------------------------------------------------------------ export manager
  function renderExport() {
    var families = $("export-families");
    var splits = $("export-splits");
    families.textContent = "";
    splits.textContent = "";
    Object.keys(countBy(state.records, function (r) { return r.task_family; })).sort().forEach(function (family) {
      var label = el("label");
      var box = document.createElement("input");
      box.type = "checkbox";
      box.value = family;
      box.checked = true;
      box.addEventListener("change", updateExportPreview);
      label.appendChild(box);
      label.appendChild(document.createTextNode(family));
      families.appendChild(label);
    });
    Object.keys(countBy(state.records, function (r) { return r.split || "unassigned"; })).sort().forEach(function (split) {
      var label = el("label");
      var box = document.createElement("input");
      box.type = "checkbox";
      box.value = split;
      box.checked = true;
      box.addEventListener("change", updateExportPreview);
      label.appendChild(box);
      label.appendChild(document.createTextNode(split));
      splits.appendChild(label);
    });
    updateExportPreview();
  }
  function selectedExportRecords() {
    var families = checkedValues("export-families");
    var splits = checkedValues("export-splits");
    return state.records.filter(function (record) {
      return families.indexOf(record.task_family) !== -1 &&
        splits.indexOf(record.split || "unassigned") !== -1;
    });
  }
  function checkedValues(id) {
    return Array.prototype.slice.call($(id).querySelectorAll("input:checked")).map(function (box) { return box.value; });
  }
  function updateExportPreview() {
    $("export-preview").textContent = selectedExportRecords().length + " records selected for download.";
  }
  $("download-export").addEventListener("click", function () {
    var records = selectedExportRecords().map(function (record) {
      return JSON.stringify({ kind: "record", data: record });
    });
    download("studio-export.jsonl", records.join("\n") + (records.length ? "\n" : ""));
  });

  // ------------------------------------------------------------ research dashboard
  function renderResearch() {
    var container = $("experiment-cards");
    container.textContent = "";
    var experiments = state.data.experiments || {};
    var names = Object.keys(experiments).sort();
    if (!names.length) {
      container.appendChild(el("p", "hint", "Experiment results ship with the demo dataset; run experiments/exp*.py to regenerate."));
      return;
    }
    names.forEach(function (name) {
      var experiment = experiments[name];
      var card = el("div", "card");
      card.appendChild(el("h3", "", name));
      card.appendChild(el("p", "", experiment.research_question || ""));
      var measurements = el("dl", "kv");
      function add(term, value) { measurements.appendChild(el("dt", "", term)); measurements.appendChild(el("dd", "", value)); }
      var flat = flattenMeasurements(experiment.measurements || {});
      Object.keys(flat).slice(0, 8).forEach(function (key) { add(key, flat[key]); });
      card.appendChild(measurements);
      if (experiment.limitations) {
        card.appendChild(el("p", "hint", "Limitations: " + (Array.isArray(experiment.limitations) ? experiment.limitations[0] : experiment.limitations)));
      }
      container.appendChild(card);
    });
  }
  function flattenMeasurements(object, prefix) {
    var out = {};
    Object.keys(object).forEach(function (key) {
      var value = object[key];
      var name = (prefix ? prefix + "." : "") + key;
      if (value && typeof value === "object") {
        var nested = flattenMeasurements(value, name);
        Object.keys(nested).forEach(function (nestedKey) { out[nestedKey] = nested[nestedKey]; });
      } else {
        out[name] = value;
      }
    });
    return out;
  }

  // ------------------------------------------------------------ boot
  function renderAll() {
    renderPipeline();
    renderExplorer();
    renderQuality();
    renderReview();
    renderPreference();
    renderLineage();
    renderSplits();
    renderExport();
    renderResearch();
  }

  tabs[0].setAttribute("aria-selected", "true");
  if (state.data) {
    activateData(state.data, true, state.data.demo_label || "");
  } else {
    document.body.appendChild(el("p", "", "Demo data missing: run python studio/generate_demo.py"));
  }
})();
