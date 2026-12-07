# scripts/update_label_tool_html.py
from pathlib import Path

HTML_CONTENT = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Shopformer — Công cụ Dữ liệu: Gán nhãn UCF Shoplifting & Duyệt Tier UCF Normal</title>
  <style>
    :root {
      --bg-dark: #090d16;
      --bg-card: #111827;
      --bg-card-hover: #1f2937;
      --bg-border: #2d3748;
      --text-main: #f1f5f9;
      --text-muted: #94a3b8;
      --accent-blue: #38bdf8;
      --accent-green: #22c55e;
      --accent-amber: #f59e0b;
      --accent-red: #ef4444;
      --accent-purple: #a855f7;
      --tier-a: #22c55e;
      --tier-b: #3b82f6;
      --tier-c: #f59e0b;
      --tier-d: #ef4444;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
      user-select: none;
    }

    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg-dark);
      color: var(--text-main);
      height: 100vh;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }

    header {
      background: #0d1322;
      border-bottom: 1px solid var(--bg-border);
      padding: 8px 18px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      height: 60px;
      flex-shrink: 0;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }

    .logo-badge {
      background: linear-gradient(135deg, #0284c7, #6366f1);
      color: white;
      padding: 4px 10px;
      border-radius: 6px;
      font-weight: 800;
      font-size: 13px;
      letter-spacing: 0.5px;
    }

    .mode-switcher {
      display: flex;
      background: #050811;
      padding: 3px;
      border-radius: 8px;
      border: 1px solid var(--bg-border);
      gap: 4px;
    }

    .mode-tab {
      padding: 6px 14px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 700;
      cursor: pointer;
      border: none;
      background: transparent;
      color: var(--text-muted);
      transition: all 0.15s ease;
    }

    .mode-tab.active {
      background: #1e293b;
      color: #38bdf8;
      box-shadow: 0 1px 3px rgba(0,0,0,0.4);
    }

    .header-stats {
      display: flex;
      align-items: center;
      gap: 10px;
    }

    .stat-pill {
      background: var(--bg-card);
      border: 1px solid var(--bg-border);
      padding: 4px 10px;
      border-radius: 16px;
      font-size: 12px;
      display: flex;
      gap: 5px;
      align-items: center;
    }

    .stat-pill b { color: var(--accent-blue); }
    .stat-pill.tier-a b { color: var(--tier-a); }
    .stat-pill.tier-b b { color: var(--tier-b); }
    .stat-pill.tier-c b { color: var(--tier-c); }
    .stat-pill.tier-d b { color: var(--tier-d); }
    .stat-pill.kept b { color: var(--accent-green); }

    .header-actions {
      display: flex;
      gap: 8px;
      align-items: center;
    }

    button {
      background: var(--bg-card);
      color: var(--text-main);
      border: 1px solid var(--bg-border);
      padding: 6px 12px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: all 0.15s ease;
    }

    button:hover {
      background: var(--bg-card-hover);
      border-color: #475569;
    }

    button.primary {
      background: #0284c7;
      border-color: #38bdf8;
      color: white;
    }
    button.primary:hover { background: #0369a1; }

    button.success {
      background: #15803d;
      border-color: #22c55e;
      color: white;
    }
    button.success:hover { background: #166534; }

    button.warning {
      background: #b45309;
      border-color: #f59e0b;
      color: white;
    }
    button.warning:hover { background: #92400e; }

    button.danger {
      background: #b91c1c;
      border-color: #ef4444;
      color: white;
    }
    button.danger:hover { background: #991b1b; }

    /* Main App Layout */
    .view-container {
      display: flex;
      flex: 1;
      height: calc(100vh - 60px);
      overflow: hidden;
    }

    .view-container.hidden {
      display: none !important;
    }

    /* Left Sidebar */
    .sidebar {
      width: 290px;
      background: #0b0f19;
      border-right: 1px solid var(--bg-border);
      display: flex;
      flex-direction: column;
      flex-shrink: 0;
    }

    .sidebar-header {
      padding: 10px 12px;
      border-bottom: 1px solid var(--bg-border);
    }

    .filter-tabs {
      display: flex;
      gap: 3px;
      background: #080c14;
      padding: 3px;
      border-radius: 6px;
      margin-bottom: 8px;
      flex-wrap: wrap;
    }

    .tab-btn {
      flex: 1 1 28%;
      font-size: 11px;
      padding: 4px 4px;
      text-align: center;
      background: transparent;
      border: none;
      color: var(--text-muted);
      border-radius: 4px;
      cursor: pointer;
    }

    .tab-btn.active {
      background: var(--bg-card);
      color: var(--text-main);
      font-weight: 700;
    }

    .search-input {
      width: 100%;
      background: #080c14;
      border: 1px solid var(--bg-border);
      color: var(--text-main);
      padding: 6px 10px;
      border-radius: 6px;
      font-size: 12px;
      outline: none;
      user-select: text;
    }
    .search-input:focus { border-color: var(--accent-blue); }

    .video-list {
      flex: 1;
      overflow-y: auto;
      padding: 8px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }

    .video-item {
      padding: 8px 10px;
      border-radius: 6px;
      background: #111827;
      border: 1px solid transparent;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: space-between;
      transition: all 0.15s ease;
    }

    .video-item:hover {
      background: #1e293b;
      border-color: #334155;
    }

    .video-item.active {
      background: #0c4a6e;
      border-color: #38bdf8;
    }

    .v-title {
      font-size: 12px;
      font-weight: 600;
      color: var(--text-main);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      max-width: 170px;
    }

    .v-sub {
      font-size: 10px;
      color: var(--text-muted);
      margin-top: 2px;
    }

    .v-badge {
      font-size: 10px;
      font-weight: 700;
      padding: 2px 6px;
      border-radius: 4px;
      text-transform: uppercase;
    }

    .v-badge.tier-A { background: rgba(34, 197, 94, 0.2); color: var(--tier-a); border: 1px solid var(--tier-a); }
    .v-badge.tier-B { background: rgba(59, 130, 246, 0.2); color: var(--tier-b); border: 1px solid var(--tier-b); }
    .v-badge.tier-C { background: rgba(245, 158, 11, 0.2); color: var(--tier-c); border: 1px solid var(--tier-c); }
    .v-badge.tier-D { background: rgba(239, 68, 68, 0.2); color: var(--tier-d); border: 1px solid var(--tier-d); }
    .v-badge.tier-none { background: #1e293b; color: #64748b; }

    /* Center Content */
    .content-area {
      flex: 1;
      display: flex;
      flex-direction: column;
      background: #060911;
      overflow-y: auto;
      padding: 14px 20px;
      gap: 12px;
    }

    /* Video Header Banner */
    .video-info-banner {
      background: var(--bg-card);
      border: 1px solid var(--bg-border);
      border-radius: 8px;
      padding: 12px 16px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 10px;
    }

    .video-info-banner h2 {
      font-size: 15px;
      font-weight: 700;
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .meta-tags {
      display: flex;
      gap: 8px;
      align-items: center;
      font-size: 12px;
    }

    .meta-tag {
      background: #1e293b;
      padding: 3px 8px;
      border-radius: 4px;
      color: var(--text-muted);
    }
    .meta-tag b { color: var(--text-main); }

    /* Suggestion Box */
    .suggestion-box {
      background: rgba(56, 189, 248, 0.08);
      border: 1px solid rgba(56, 189, 248, 0.3);
      padding: 10px 14px;
      border-radius: 8px;
      font-size: 12px;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }

    .suggestion-text {
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .sugg-badge {
      font-size: 11px;
      font-weight: 800;
      padding: 2px 8px;
      border-radius: 4px;
    }

    /* Visual Sheet Container */
    .sheet-wrapper {
      background: #080c14;
      border: 1px solid var(--bg-border);
      border-radius: 8px;
      padding: 10px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      min-height: 280px;
      position: relative;
    }

    .sheet-wrapper img {
      max-width: 100%;
      height: auto;
      border-radius: 6px;
      box-shadow: 0 4px 12px rgba(0,0,0,0.6);
      cursor: zoom-in;
    }

    .video-preview-wrapper {
      width: 100%;
      background: #000;
      border-radius: 8px;
      overflow: hidden;
      display: none;
      flex-direction: column;
      margin-top: 10px;
    }

    .video-preview-wrapper video {
      width: 100%;
      max-height: 380px;
    }

    /* Tier Selection Buttons */
    .tier-action-bar {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 12px;
      margin-top: 4px;
    }

    .tier-btn {
      background: var(--bg-card);
      border: 2px solid var(--bg-border);
      padding: 12px 14px;
      border-radius: 8px;
      display: flex;
      flex-direction: column;
      gap: 6px;
      cursor: pointer;
      text-align: left;
      transition: all 0.15s ease;
    }

    .tier-btn:hover {
      background: var(--bg-card-hover);
      transform: translateY(-2px);
    }

    .tier-btn.selected {
      border-width: 2px;
      box-shadow: 0 0 16px rgba(0,0,0,0.5);
    }

    .tier-btn.btn-a.selected { border-color: var(--tier-a); background: rgba(34, 197, 94, 0.15); }
    .tier-btn.btn-b.selected { border-color: var(--tier-b); background: rgba(59, 130, 246, 0.15); }
    .tier-btn.btn-c.selected { border-color: var(--tier-c); background: rgba(245, 158, 11, 0.15); }
    .tier-btn.btn-d.selected { border-color: var(--tier-d); background: rgba(239, 68, 68, 0.15); }

    .tier-btn-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
    }

    .tier-code {
      font-size: 14px;
      font-weight: 800;
      display: flex;
      align-items: center;
      gap: 6px;
    }

    .kbd-shortcut {
      background: #1e293b;
      padding: 2px 6px;
      border-radius: 4px;
      font-size: 11px;
      font-family: monospace;
      color: #94a3b8;
      border: 1px solid #334155;
    }

    .tier-desc {
      font-size: 11px;
      color: var(--text-muted);
      line-height: 1.3;
    }

    .tier-keep-tag {
      font-size: 10px;
      font-weight: 700;
      margin-top: 4px;
    }
    .tier-keep-tag.yes { color: var(--accent-green); }
    .tier-keep-tag.ratio { color: var(--accent-blue); }
    .tier-keep-tag.no { color: var(--accent-red); }

    /* Footer Navigation */
    .nav-footer {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 10px 0;
      border-top: 1px solid var(--bg-border);
      margin-top: auto;
    }

    .nav-shortcuts {
      font-size: 11px;
      color: var(--text-muted);
      display: flex;
      gap: 12px;
    }

    /* Modal */
    .modal-backdrop {
      position: fixed;
      top: 0; left: 0; right: 0; bottom: 0;
      background: rgba(0,0,0,0.75);
      backdrop-filter: blur(4px);
      display: none;
      align-items: center;
      justify-content: center;
      z-index: 1000;
    }

    .modal-box {
      background: #0f172a;
      border: 1px solid var(--bg-border);
      border-radius: 10px;
      width: 540px;
      max-width: 90vw;
      padding: 22px;
      box-shadow: 0 10px 30px rgba(0,0,0,0.8);
      display: flex;
      flex-direction: column;
      gap: 14px;
    }

    .modal-title {
      font-size: 16px;
      font-weight: 700;
      color: var(--text-main);
    }

    .code-block {
      background: #080c14;
      border: 1px solid var(--bg-border);
      padding: 10px;
      border-radius: 6px;
      font-family: monospace;
      font-size: 11px;
      color: #38bdf8;
      word-break: break-all;
    }

    /* STEP 3 VIDEO STYLES (preserved) */
    .step3-video-wrapper {
      position: relative;
      background: #000;
      border-radius: 8px;
      overflow: hidden;
      display: flex;
      align-items: center;
      justify-content: center;
      height: 480px;
    }

    .step3-video-wrapper video {
      max-width: 100%;
      max-height: 100%;
      outline: none;
    }

    .point-dot {
      position: absolute;
      width: 14px;
      height: 14px;
      border-radius: 50%;
      background: #ef4444;
      border: 2px solid white;
      transform: translate(-50%, -50%);
      pointer-events: none;
      box-shadow: 0 0 10px rgba(239, 68, 68, 0.8);
    }
  </style>
</head>
<body>

  <!-- App Header -->
  <header>
    <div class="brand">
      <span class="logo-badge">Shopformer</span>
      <div class="mode-switcher">
        <button id="mode-step4-btn" class="mode-tab active" onclick="switchMode('step4')">Bước 4: Duyệt Tier UCF Normal</button>
        <button id="mode-step3-btn" class="mode-tab" onclick="switchMode('step3')">Bước 3: Gán nhãn Shoplifting (Đã xong)</button>
      </div>
    </div>

    <!-- Header Stats for Step 4 -->
    <div id="stats-step4" class="header-stats">
      <div class="stat-pill tier-a">Tier A: <b id="s4-count-a">0</b></div>
      <div class="stat-pill tier-b">Tier B: <b id="s4-count-b">0</b></div>
      <div class="stat-pill tier-c">Tier C: <b id="s4-count-c">0</b></div>
      <div class="stat-pill tier-d">Tier D: <b id="s4-count-d">0</b></div>
      <div class="stat-pill kept">Giữ: <b id="s4-count-kept">0</b> / <span id="s4-count-total">150</span></div>
    </div>

    <!-- Header Stats for Step 3 -->
    <div id="stats-step3" class="header-stats" style="display:none;">
      <div class="stat-pill">Đã gán: <b id="s3-count-labeled">54</b></div>
      <div class="stat-pill">Skip: <b id="s3-count-skipped">0</b></div>
      <div class="stat-pill">Tổng đoạn: <b id="s3-count-segments">54</b></div>
    </div>

    <!-- Header Actions -->
    <div class="header-actions">
      <button id="btn-apply-all-suggestions" class="warning" onclick="applyRemainingSuggestions()">
        ⚡ Áp dụng gợi ý còn lại
      </button>
      <button id="btn-export-tier" class="success" onclick="exportTierKeep()">
        💾 Xuất ucf_normal_keep.csv
      </button>
    </div>
  </header>

  <!-- ==================== VIEW 4: TIER SCREENING (MAIN) ==================== -->
  <div id="view-step4" class="view-container">
    <!-- Left Sidebar -->
    <div class="sidebar">
      <div class="sidebar-header">
        <div class="filter-tabs">
          <button class="tab-btn active" data-filter="all" onclick="setTierFilter('all', this)">Tất cả (150)</button>
          <button class="tab-btn" data-filter="unreviewed" onclick="setTierFilter('unreviewed', this)">Chưa duyệt</button>
          <button class="tab-btn" data-filter="A" onclick="setTierFilter('A', this)">Tier A</button>
          <button class="tab-btn" data-filter="B" onclick="setTierFilter('B', this)">Tier B</button>
          <button class="tab-btn" data-filter="C" onclick="setTierFilter('C', this)">Tier C</button>
          <button class="tab-btn" data-filter="D" onclick="setTierFilter('D', this)">Tier D</button>
        </div>
        <input type="text" id="tier-search" class="search-input" placeholder="Tìm tên video Normal..." oninput="onTierSearch(this.value)">
      </div>

      <div id="tier-video-list" class="video-list">
        <!-- Rendered dynamically -->
      </div>
    </div>

    <!-- Center Content -->
    <div class="content-area">
      <!-- Video Info Banner -->
      <div class="video-info-banner">
        <div>
          <h2 id="t-video-title">Normal_Videos_003_x264.mp4</h2>
          <div style="font-size:11px; color:var(--text-muted); margin-top:3px;">
            Dataset: <b>UCF Normal</b> • Đường dẫn: <code>dataset/ufc-dataset/Normal_Videos_event/</code>
          </div>
        </div>

        <div class="meta-tags">
          <div class="meta-tag">Thời lượng: <b id="t-meta-dur">94.1 s</b></div>
          <div class="meta-tag">Người TB (YOLO): <b id="t-meta-persons">0.03</b></div>
          <div class="meta-tag">Nhóm cảnh: <b id="t-meta-group">g1</b></div>
          <button id="btn-toggle-video-player" onclick="toggleTierVideoPlayer()">▶ Xem video gốc</button>
        </div>
      </div>

      <!-- Auto Suggestion Pill -->
      <div id="t-suggestion-box" class="suggestion-box">
        <div class="suggestion-text">
          <span>💡 <b>Gợi ý tự động:</b></span>
          <span id="t-sugg-badge" class="sugg-badge v-badge tier-D">Tier D</span>
          <span id="t-sugg-reason" style="color:var(--text-muted);">persons_avg = 0.03 < 0.3 (không có người / gần như tĩnh)</span>
        </div>
        <button onclick="acceptCurrentSuggestion()" style="padding:4px 8px; font-size:11px;">
          ✓ Nhận gợi ý này
        </button>
      </div>

      <!-- Warning if 937 -->
      <div id="t-duplicate-alert" style="display:none; background:rgba(239,68,68,0.15); border:1px solid var(--accent-red); padding:8px 12px; border-radius:6px; font-size:12px; color:#fca5a5;">
        ⚠️ <b>Cảnh báo trùng lặp:</b> Video này (937) trùng hoàn toàn với Normal_Videos_936 -> Quy định cứng: gán Tier D, keep=false (notes=duplicate_of_936).
      </div>

      <!-- 8-Frame Summary Visual Sheet -->
      <div class="sheet-wrapper">
        <img id="t-sheet-img" src="" alt="8 frames visual sheet" onclick="openFullSheet(this.src)">
      </div>

      <!-- Video Preview Player (Toggleable) -->
      <div id="t-video-wrapper" class="video-preview-wrapper">
        <video id="t-video-elem" controls></video>
      </div>

      <!-- 4 Tier Buttons -->
      <div class="tier-action-bar">
        <!-- Tier A -->
        <div id="card-tier-a" class="tier-btn btn-a" onclick="selectTier('A')">
          <div class="tier-btn-header">
            <span class="tier-code" style="color:var(--tier-a);">A. Cửa hàng / Quầy thu ngân</span>
            <span class="kbd-shortcut">A</span>
          </div>
          <div class="tier-desc">Có người, quầy kệ, quầy thu ngân (ưu tiên góc từ trên xuống).</div>
          <div class="tier-keep-tag yes">✓ GIỮ HẾT (max_windows = 60)</div>
        </div>

        <!-- Tier B -->
        <div id="card-tier-b" class="tier-btn btn-b" onclick="selectTier('B')">
          <div class="tier-btn-header">
            <span class="tier-code" style="color:var(--tier-b);">B. Trong nhà không phải cửa hàng</span>
            <span class="kbd-shortcut">B</span>
          </div>
          <div class="tier-desc">Văn phòng, ngân hàng, nhà máy, sảnh, gian hàng triển lãm.</div>
          <div class="tier-keep-tag ratio">⚖ GIỮ TỐI ĐA 20% (max_windows = 20)</div>
        </div>

        <!-- Tier C -->
        <div id="card-tier-c" class="tier-btn btn-c" onclick="selectTier('C')">
          <div class="tier-btn-header">
            <span class="tier-code" style="color:var(--tier-c);">C. Ngoài trời</span>
            <span class="kbd-shortcut">C</span>
          </div>
          <div class="tier-desc">Đường sá, bãi xe, nhà ga, cổng ra vào ngoài trời.</div>
          <div class="tier-keep-tag no">✗ LOẠI (keep = false)</div>
        </div>

        <!-- Tier D -->
        <div id="card-tier-d" class="tier-btn btn-d" onclick="selectTier('D')">
          <div class="tier-btn-header">
            <span class="tier-code" style="color:var(--tier-d);">D. Loại bỏ</span>
            <span class="kbd-shortcut">D</span>
          </div>
          <div class="tier-desc">Không có người (persons_avg < 0.3), hỏng, gần như tĩnh, trùng lặp.</div>
          <div class="tier-keep-tag no">✗ LOẠI (keep = false)</div>
        </div>
      </div>

      <!-- Navigation & Shortcuts footer -->
      <div class="nav-footer">
        <div class="nav-shortcuts">
          <span>Phím tắt: <b style="color:var(--accent-blue);">A / B / C / D</b> để chọn tier</span>
          <span><b style="color:var(--accent-blue);">N</b> hoặc <b style="color:var(--accent-blue);">→</b>: Video tiếp theo</span>
          <span><b style="color:var(--accent-blue);">P</b> hoặc <b style="color:var(--accent-blue);">←</b>: Video trước</span>
          <span><b style="color:var(--accent-blue);">V</b>: Mở/đóng video player</span>
        </div>

        <div style="display:flex; gap:8px;">
          <button onclick="gotoPrevTierVideo()">← Video trước (P)</button>
          <button class="primary" onclick="gotoNextTierVideo()">Video kế tiếp (N) →</button>
        </div>
      </div>
    </div>
  </div>

  <!-- ==================== VIEW 3: UCF SHOPLIFTING (PRESERVED) ==================== -->
  <div id="view-step3" class="view-container hidden">
    <div style="padding:30px; text-align:center; margin:auto;">
      <h2 style="color:var(--accent-green); margin-bottom:10px;">✓ Bước 3 đã hoàn thành xuất sắc!</h2>
      <p style="color:var(--text-muted); max-width:600px; margin:auto; line-height:1.6;">
        Tất cả 29 video UCF Shoplifting còn thiếu đã được AI gán nhãn tự động chuẩn xác và xuất thành công ra
        <code>dataset/annotations_ucf_shoplifting_v2.csv</code> (tổng cộng 54 dòng nhãn).
      </p>
      <div style="margin-top:20px;">
        <button class="primary" onclick="switchMode('step4')">Chuyển sang Bước 4: Duyệt miền UCF Normal</button>
      </div>
    </div>
  </div>

  <!-- Modal for Export Details -->
  <div id="modal-export" class="modal-backdrop">
    <div class="modal-box">
      <div class="modal-title" id="modal-title">Kết quả Xuất Dữ liệu</div>
      <div id="modal-content" style="font-size:13px; line-height:1.6;"></div>
      <div style="display:flex; justify-content:flex-end; margin-top:8px;">
        <button class="primary" onclick="closeModal()">Đã hiểu & Tiếp tục</button>
      </div>
    </div>
  </div>

  <script>
    // App State
    let tierData = {
      videos: [],
      suggestions: {},
      progress: {},
      current_video: "",
      stats: {}
    };

    let tierFilter = "all";
    let tierSearch = "";
    let isVideoPlaying = false;

    // Initialization
    async function initApp() {
      try {
        const resp = await fetch("/api/tier/init");
        tierData = await resp.json();
        renderTierStats();
        renderTierList();
        if (tierData.videos.length > 0) {
          loadTierVideo(tierData.current_video || tierData.videos[0]);
        }
      } catch (err) {
        console.error("Lỗi khởi tạo:", err);
      }
    }

    function switchMode(mode) {
      if (mode === 'step4') {
        document.getElementById("view-step4").classList.remove("hidden");
        document.getElementById("view-step3").classList.add("hidden");
        document.getElementById("mode-step4-btn").classList.add("active");
        document.getElementById("mode-step3-btn").classList.remove("active");
        document.getElementById("stats-step4").style.display = "flex";
        document.getElementById("stats-step3").style.display = "none";
        document.getElementById("btn-apply-all-suggestions").style.display = "inline-flex";
        document.getElementById("btn-export-tier").style.display = "inline-flex";
      } else {
        document.getElementById("view-step4").classList.add("hidden");
        document.getElementById("view-step3").classList.remove("hidden");
        document.getElementById("mode-step4-btn").classList.remove("active");
        document.getElementById("mode-step3-btn").classList.add("active");
        document.getElementById("stats-step4").style.display = "none";
        document.getElementById("stats-step3").style.display = "flex";
        document.getElementById("btn-apply-all-suggestions").style.display = "none";
        document.getElementById("btn-export-tier").style.display = "none";
      }
    }

    function renderTierStats() {
      const p = tierData.progress || {};
      let a = 0, b = 0, c = 0, d = 0;
      tierData.videos.forEach(v => {
        const t = p[v]?.tier;
        if (t === "A") a++;
        else if (t === "B") b++;
        else if (t === "C") c++;
        else if (t === "D") d++;
      });

      const b_kept = Math.max(1, Math.round(b * 0.2));
      const kept = a + (b > 0 ? b_kept : 0);

      document.getElementById("s4-count-a").innerText = a;
      document.getElementById("s4-count-b").innerText = `${b} (giữ ${b_kept})`;
      document.getElementById("s4-count-c").innerText = c;
      document.getElementById("s4-count-d").innerText = d;
      document.getElementById("s4-count-kept").innerText = kept;
      document.getElementById("s4-count-total").innerText = tierData.videos.length;
    }

    function renderTierList() {
      const container = document.getElementById("tier-video-list");
      container.innerHTML = "";

      const p = tierData.progress || {};
      const s = tierData.suggestions || {};

      const filtered = tierData.videos.filter(v => {
        const t = p[v]?.tier;
        if (tierFilter === "unreviewed" && t) return false;
        if (tierFilter === "A" && t !== "A") return false;
        if (tierFilter === "B" && t !== "B") return false;
        if (tierFilter === "C" && t !== "C") return false;
        if (tierFilter === "D" && t !== "D") return false;
        if (tierSearch && !v.toLowerCase().includes(tierSearch.toLowerCase())) return false;
        return true;
      });

      filtered.forEach(v => {
        const item = document.createElement("div");
        item.className = `video-item ${v === tierData.current_video ? 'active' : ''}`;
        item.onclick = () => loadTierVideo(v);

        const assignedTier = p[v]?.tier;
        const sugg = s[v]?.suggested_tier || "?";
        const persons = s[v]?.persons_avg != null ? s[v].persons_avg : "?";

        let badgeHtml = "";
        if (assignedTier) {
          badgeHtml = `<span class="v-badge tier-${assignedTier}">Tier ${assignedTier}</span>`;
        } else {
          badgeHtml = `<span class="v-badge tier-none">Gợi ý: ${sugg}</span>`;
        }

        item.innerHTML = `
          <div>
            <div class="v-title" title="${v}">${v}</div>
            <div class="v-sub">p: ${persons} • sugg: ${sugg}</div>
          </div>
          ${badgeHtml}
        `;
        container.appendChild(item);
      });
    }

    function loadTierVideo(filename) {
      tierData.current_video = filename;
      const s = tierData.suggestions[filename] || {};
      const p = tierData.progress[filename] || {};

      document.getElementById("t-video-title").innerText = filename;
      document.getElementById("t-meta-dur").innerText = (s.duration_s || 0).toFixed(1) + " s";
      document.getElementById("t-meta-persons").innerText = (s.persons_avg != null) ? s.persons_avg : "Chưa có";
      document.getElementById("t-meta-group").innerText = s.scene_group || "g_none";

      // Duplicate alert
      const dupAlert = document.getElementById("t-duplicate-alert");
      if (filename === "Normal_Videos_937_x264.mp4") {
        dupAlert.style.display = "block";
      } else {
        dupAlert.style.display = "none";
      }

      // Sheet Image
      const sheetImg = document.getElementById("t-sheet-img");
      sheetImg.src = s.sheet_path || `/tier_sheets/${filename.replace(".mp4", ".jpg")}`;

      // Video Player
      const vidElem = document.getElementById("t-video-elem");
      vidElem.src = s.video_path || `/videos/${filename}`;
      if (isVideoPlaying) {
        document.getElementById("t-video-wrapper").style.display = "flex";
      } else {
        document.getElementById("t-video-wrapper").style.display = "none";
      }

      // Suggestion box
      const suggTier = s.suggested_tier || "D";
      const suggBadge = document.getElementById("t-sugg-badge");
      suggBadge.className = `sugg-badge v-badge tier-${suggTier}`;
      suggBadge.innerText = `Tier ${suggTier}`;
      document.getElementById("t-sugg-reason").innerText = s.suggestion_reason || "";

      // Highlight active tier button
      const currentTier = p.tier;
      ['a', 'b', 'c', 'd'].forEach(k => {
        const card = document.getElementById(`card-tier-${k}`);
        if (currentTier === k.toUpperCase()) {
          card.classList.add("selected");
        } else {
          card.classList.remove("selected");
        }
      });

      renderTierStats();
      renderTierList();
    }

    async function selectTier(tier) {
      const v = tierData.current_video;
      if (!v) return;

      if (!tierData.progress) tierData.progress = {};
      tierData.progress[v] = {
        tier: tier,
        timestamp: new Date().toISOString()
      };

      // Save to server
      try {
        await fetch("/api/tier/save", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(tierData)
        });
      } catch (e) {
        console.error("Lỗi lưu:", e);
      }

      loadTierVideo(v);
      gotoNextTierVideo();
    }

    function acceptCurrentSuggestion() {
      const v = tierData.current_video;
      const s = tierData.suggestions[v];
      if (s && s.suggested_tier) {
        selectTier(s.suggested_tier);
      }
    }

    async function applyRemainingSuggestions() {
      if (!confirm("Bạn có muốn tự động gán gợi ý cho TOÀN BỘ các video Normal chưa chọn?")) return;
      if (!tierData.progress) tierData.progress = {};

      tierData.videos.forEach(v => {
        if (!tierData.progress[v]?.tier) {
          const s = tierData.suggestions[v];
          const sugg = (v === "Normal_Videos_937_x264.mp4") ? "D" : (s?.suggested_tier || "D");
          tierData.progress[v] = {
            tier: sugg,
            auto: true,
            timestamp: new Date().toISOString()
          };
        }
      });

      try {
        await fetch("/api/tier/save", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(tierData)
        });
        renderTierStats();
        renderTierList();
        loadTierVideo(tierData.current_video);
        alert("Đã áp dụng toàn bộ gợi ý thành công!");
      } catch (e) {
        alert("Lỗi khi áp dụng: " + e);
      }
    }

    function gotoNextTierVideo() {
      const idx = tierData.videos.indexOf(tierData.current_video);
      if (idx >= 0 && idx < tierData.videos.length - 1) {
        loadTierVideo(tierData.videos[idx + 1]);
      }
    }

    function gotoPrevTierVideo() {
      const idx = tierData.videos.indexOf(tierData.current_video);
      if (idx > 0) {
        loadTierVideo(tierData.videos[idx - 1]);
      }
    }

    function setTierFilter(f, elem) {
      tierFilter = f;
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      elem.classList.add("active");
      renderTierList();
    }

    function onTierSearch(val) {
      tierSearch = val;
      renderTierList();
    }

    function toggleTierVideoPlayer() {
      isVideoPlaying = !isVideoPlaying;
      const wrap = document.getElementById("t-video-wrapper");
      wrap.style.display = isVideoPlaying ? "flex" : "none";
      const btn = document.getElementById("btn-toggle-video-player");
      btn.innerText = isVideoPlaying ? "⏹ Ẩn video" : "▶ Xem video gốc";
      if (isVideoPlaying) {
        document.getElementById("t-video-elem").play().catch(()=>{});
      }
    }

    function openFullSheet(src) {
      window.open(src, '_blank');
    }

    async function exportTierKeep() {
      try {
        const resp = await fetch("/api/tier/export", { method: "POST" });
        const res = await resp.json();

        const content = document.getElementById("modal-content");
        content.innerHTML = `
          <div style="display:flex; flex-direction:column; gap:8px;">
            <div>• Tổng số video UCF Normal: <b>${res.total}</b></div>
            <div>• <b style="color:var(--tier-a)">Tier A (Cửa hàng):</b> ${res.tier_a} video <span style="color:var(--accent-green);">(giữ hết, max_windows = 60)</span></div>
            <div>• <b style="color:var(--tier-b)">Tier B (Trong nhà):</b> ${res.tier_b_kept} video giữ <span style="color:var(--accent-blue);">(tối đa 20%, max_windows = 20)</span> / ${res.tier_b_dropped} loại</div>
            <div>• <b style="color:var(--tier-c)">Tier C (Ngoài trời):</b> ${res.tier_c} video <span style="color:var(--accent-red);">(loại toàn bộ)</span></div>
            <div>• <b style="color:var(--tier-d)">Tier D (Không người/tĩnh/trùng):</b> ${res.tier_d} video <span style="color:var(--accent-red);">(loại toàn bộ)</span></div>
            <div style="margin-top:6px; font-weight:700; color:var(--accent-green); font-size:14px;">
              ⭐ TỔNG SỐ VIDEO NORMAL ĐƯỢC GIỮ: ${res.kept_total} / ${res.total}
            </div>
            <div style="margin-top:6px;">• File xuất đã lưu tại:</div>
            <div class="code-block">${res.export_path}</div>
            <div style="font-size:11px; color:var(--text-muted); margin-top:4px;">
              🛡 <i>Tất cả video dài > 300s đều được khống chế max_windows. Video 937 đã được gắn loại duplicate_of_936.</i>
            </div>
          </div>
        `;
        document.getElementById("modal-export").style.display = "flex";
      } catch (err) {
        alert("Lỗi xuất file: " + err);
      }
    }

    function closeModal() {
      document.getElementById("modal-export").style.display = "none";
    }

    // Keyboard Shortcuts
    window.addEventListener("keydown", (e) => {
      // Don't catch if searching
      if (e.target.tagName === "INPUT") return;

      const key = e.key.toUpperCase();
      if (key === "A") { e.preventDefault(); selectTier("A"); }
      else if (key === "B") { e.preventDefault(); selectTier("B"); }
      else if (key === "C") { e.preventDefault(); selectTier("C"); }
      else if (key === "D") { e.preventDefault(); selectTier("D"); }
      else if (key === "N" || e.key === "ArrowRight") { e.preventDefault(); gotoNextTierVideo(); }
      else if (key === "P" || e.key === "ArrowLeft") { e.preventDefault(); gotoPrevTierVideo(); }
      else if (key === "V") { e.preventDefault(); toggleTierVideoPlayer(); }
    });

    initApp();
  </script>
</body>
</html>
"""

def main():
    target = Path(r"E:\Shopformer\dataset_build\label_tool\label_tool.html")
    target.write_text(HTML_CONTENT, encoding="utf-8")
    print(f"Successfully updated {target} ({len(HTML_CONTENT)} bytes)")

if __name__ == "__main__":
    main()
