import React from 'react';
import { clipFileName, formatDateTimeVN, formatTimeOnly, shortEventId } from '../utils/format';

export default function LiveTab({ activeModel, activeTrackId, cooldownSec, currentScore, detConf, doorData, handleConfigUpdate, handleDoorCommand, handleStartPipeline, handleStopPipeline, isDoorLocked, kWindows, liveChartPoints, pendingEvents, pipelineStatus, remainingTtl, renderLineChart, selectedEvent, selectedVideoPath, sendMqttAlert, setActiveModel, setActiveTab, setCooldownSec, setDetConf, setKWindows, setSelectedEventId, setShowLockModal, setShowSourceModal, setSourceMode, setThreshold, setUseDirectPort8001, sourceMode, streamUrl, threshold, totalCount, useDirectPort8001 }) {
  return (
        <>
          <div className="main-grid-2col">
            {/* LEFT COLUMN */}
            <div className="left-stack">
              {/* Card 1: Camera trực tiếp */}
              <div className="ui-card">
                <div className="card-header-row">
                  <div className="card-title">Camera trực tiếp</div>
                  <div className="controls-group">
                    <div className="segmented-group">
                      <button
                        type="button"
                        className={`seg-btn ${sourceMode === 'webcam' ? 'active' : ''}`}
                        onClick={() => {
                          setSourceMode('webcam');
                          handleStartPipeline('webcam');
                        }}
                      >
                        Webcam
                      </button>
                      <button
                        type="button"
                        className={`seg-btn ${sourceMode === 'file' ? 'active' : ''}`}
                        onClick={() => {
                          setSourceMode('file');
                          setShowSourceModal(true);
                        }}
                      >
                        Tải video lên
                      </button>
                      <button
                        type="button"
                        className={`seg-btn ${sourceMode === 'rtsp' ? 'active' : ''}`}
                        onClick={() => {
                          setSourceMode('rtsp');
                          setShowSourceModal(true);
                        }}
                      >
                        RTSP
                      </button>
                    </div>
                    <button
                      type="button"
                      className="btn btn-start"
                      onClick={() =>
                        handleStartPipeline(
                          sourceMode === 'webcam' ? 'webcam' : sourceMode === 'rtsp' ? 'rtsp' : 'file',
                          selectedVideoPath
                        )
                      }
                    >
                      Bắt đầu
                    </button>
                    <button type="button" className="btn btn-stop" onClick={handleStopPipeline}>
                      Dừng
                    </button>
                  </div>
                </div>

                {/* Video Viewport */}
                <div className="video-viewport">
                  <div className="viewport-top-bar">
                    <div className="live-indicator">
                      <span className={`dot ${pipelineStatus.running ? 'red' : 'amber'}`} />
                      <span>
                        {pipelineStatus.running ? `LIVE · ${pipelineStatus.cam_id || 'cam_01'}` : `CHỜ LUỒNG · ${pipelineStatus.cam_id || 'cam_01'}`}
                      </span>
                    </div>
                    <div style={{ color: '#94a3b8' }}>
                      {pipelineStatus.running
                        ? `${pipelineStatus.source_name || selectedVideoPath.split('/').pop()} · ${Number(pipelineStatus.fps || 0).toFixed(1)} FPS`
                        : `${selectedVideoPath.split('/').pop()} · 23.4 FPS`}
                    </div>
                  </div>

                  <div className="viewport-stage">
                    {pipelineStatus.running ? (
                      <img
                        src={streamUrl}
                        alt="Camera trực tiếp cam_01"
                        className="live-stream-img"
                        onError={() => {
                          if (!useDirectPort8001) setUseDirectPort8001(true);
                        }}
                      />
                    ) : (
                      <div className="mock-scene">
                        <div className="mock-shelf-left" />
                        <div className="mock-shelf-right" />
                        <div className="mock-floor-line" />

                        {/* Person 1: Normal customer ID 3 */}
                        <div className="person-bbox normal">
                          <span className="bbox-tag normal">ID 3 · 0.12</span>
                          <div className="silhouette-head" />
                          <div className="silhouette-body" />
                        </div>

                        {/* Person 2: Suspicious track ID 5 */}
                        <div className="person-bbox suspect">
                          <span className="bbox-tag suspect">ID 5 · 0.87 NGHI VẤN</span>
                          <div className="silhouette-head" />
                          <div className="silhouette-body" />
                        </div>

                        {/* Center action button */}
                        <div className="mock-overlay-action">
                          <button
                            type="button"
                            className="glass-pill-btn"
                            onClick={() => handleStartPipeline('file', selectedVideoPath)}
                          >
                            ▶ Bắt đầu phân tích trực tiếp
                          </button>
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Bottom score bar */}
                  {(() => {
                    const displayScore = pipelineStatus.running
                      ? currentScore
                      : (currentScore > 0 ? currentScore : 0.87);
                    const isOver = displayScore >= threshold;
                    return (
                      <div className="current-score-row">
                        <span className="current-score-label">Điểm hiện tại</span>
                        <div className="score-bar-track">
                          <div
                            className="score-bar-fill"
                            style={{
                              width: `${Math.min(100, Math.max(0, displayScore * 100))}%`,
                              background: isOver
                                ? 'linear-gradient(90deg, #ef4444 0%, #f87171 100%)'
                                : 'linear-gradient(90deg, #3b82f6 0%, #34d399 100%)',
                            }}
                          />
                          <div
                            className="score-bar-threshold-mark"
                            style={{ left: `${Math.min(98, Math.max(2, threshold * 100))}%` }}
                            title={`Ngưỡng ${Number(threshold).toFixed(2)}`}
                          />
                        </div>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                          <span
                            className="current-score-val"
                            style={{ color: isOver ? '#f87171' : '#34d399' }}
                          >
                            {Number(displayScore).toFixed(2)}
                          </span>
                          <span
                            className="decision-badge"
                            style={{ background: '#192640', color: '#93c5fd', fontSize: '0.74rem', padding: '2px 8px' }}
                          >
                            {activeTrackId}
                          </span>
                        </div>
                      </div>
                    );
                  })()}
                </div>

                <div className="viewport-caption">
                  {pipelineStatus.error ? (
                    <span style={{ color: '#f87171', fontWeight: 600 }}>⚠️ {pipelineStatus.error}</span>
                  ) : pipelineStatus.running ? (
                    `Đang phân tích trực tiếp: ${pipelineStatus.source_name || 'cam_01'} · Số người trong khung hình: ${pipelineStatus.people_count || 0} · Tốc độ: ${Number(pipelineStatus.fps || 0).toFixed(1)} FPS · Trạng thái: ${pipelineStatus.state}`
                  ) : (
                    'Bố cục minh họa với dữ liệu mẫu. Khi chạy thật, đây là luồng video từ camera kèm khung quanh từng người.'
                  )}
                </div>
              </div>

              {/* Card 2: Điểm nghi trộm theo thời gian */}
              <div className="ui-card">
                <div className="card-header-row">
                  <div className="card-title">
                    Điểm nghi trộm theo thời gian · <span style={{ color: '#38bdf8', fontSize: '0.80rem', fontWeight: 500 }}>{pipelineStatus.model_name || 'VideoMAE (model.safetensors)'}</span>
                  </div>
                  <div className="chart-legend">
                    <span style={{ color: '#38bdf8' }}>● {activeTrackId}</span>
                    <span style={{ color: '#f59e0b' }}>- - Ngưỡng cảnh báo ({Number(threshold).toFixed(2)})</span>
                  </div>
                </div>

                {renderLineChart(liveChartPoints, threshold, false)}

                <div className="config-controls-grid">
                  <div className="field-group">
                    <div className="field-label-row">
                      <span>Ngưỡng cảnh báo trộm</span>
                      <span className="field-val">{Number(threshold).toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min="0.10"
                      max="0.95"
                      step="0.01"
                      value={threshold}
                      className="range-slider"
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        setThreshold(v);
                        handleConfigUpdate(v, kWindows, cooldownSec, sendMqttAlert, detConf);
                      }}
                    />
                  </div>

                  <div className="field-group">
                    <div className="field-label-row">
                      <span>Độ nhạy phát hiện người (YOLO)</span>
                      <span className="field-val">{Number(detConf).toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min="0.15"
                      max="0.80"
                      step="0.05"
                      value={detConf}
                      className="range-slider"
                      title="Tăng ngưỡng để loại bỏ kệ hàng, giá treo áo bị nhận diện nhầm"
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        setDetConf(v);
                        handleConfigUpdate(threshold, kWindows, cooldownSec, sendMqttAlert, v);
                      }}
                    />
                  </div>

                  <div className="field-group">
                    <div className="field-label-row">
                      <span>K cửa sổ liên tiếp</span>
                    </div>
                    <input
                      type="number"
                      min="1"
                      max="10"
                      value={kWindows}
                      className="num-input"
                      onChange={(e) => {
                        const v = Math.max(1, parseInt(e.target.value || '2', 10));
                        setKWindows(v);
                        handleConfigUpdate(threshold, v, cooldownSec, sendMqttAlert, detConf);
                      }}
                    />
                  </div>

                  <div className="field-group">
                    <div className="field-label-row">
                      <span>Cooldown (giây)</span>
                    </div>
                    <input
                      type="number"
                      min="1"
                      max="120"
                      value={cooldownSec}
                      className="num-input"
                      onChange={(e) => {
                        const v = Math.max(1, parseInt(e.target.value || '10', 10));
                        setCooldownSec(v);
                        handleConfigUpdate(threshold, kWindows, v, sendMqttAlert, detConf);
                      }}
                    />
                  </div>
                  <div className="field-group">
                    <div className="field-label-row">
                      <span>Mô hình VideoMAE</span>
                    </div>
                    <select
                      className="select-input"
                      value={activeModel}
                      onChange={(e) => {
                        const val = e.target.value;
                        setActiveModel(val);
                        handleConfigUpdate(threshold, kWindows, cooldownSec, sendMqttAlert, detConf, val);
                      }}
                    >
                      <option value="tan">Model A</option>
                      <option value="awais1718">Model B</option>
                    </select>
                  </div>
                </div>
              </div>
            </div>

            {/* RIGHT COLUMN */}
            <div className="right-stack">
              {/* Card 1: Điều khiển cửa ra vào */}
              <div className="ui-card">
                <div className="card-title" style={{ marginBottom: '14px' }}>
                  Điều khiển cửa ra vào
                </div>

                <div className={`door-badge ${isDoorLocked ? 'locked' : 'unlocked'}`}>
                  <span>{isDoorLocked ? `🔒 CỬA ĐANG KHÓA (Servo 90° · TTL ${remainingTtl}s)` : '🔓 CỬA ĐANG MỞ (Servo 0°)'}</span>
                </div>

                <div className="door-meta-line" style={{ marginBottom: '14px' }}>
                  Tự khóa: TẮT (yêu cầu admin duyệt) · Sự kiện: {doorData?.door_status?.event_id ? shortEventId(doorData.door_status.event_id) : '—'}
                </div>

                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px', marginBottom: '14px' }}>
                  <button
                    type="button"
                    className="btn btn-red"
                    style={{ padding: '12px 14px', fontSize: '0.9rem', borderRadius: '10px', fontWeight: 700 }}
                    onClick={() => setShowLockModal(true)}
                  >
                    Khóa cửa (45s)
                  </button>
                  <button
                    type="button"
                    className="btn btn-start"
                    style={{ padding: '12px 14px', fontSize: '0.9rem', borderRadius: '10px', fontWeight: 700 }}
                    onClick={() => handleDoorCommand('unlock', 'Mở cửa ưu tiên', selectedEvent?.event_id, 0)}
                  >
                    Mở cửa ngay
                  </button>
                </div>

                <div className="amber-note-box">
                  Lệnh khóa luôn có thời hạn 45 giây rồi tự mở. Mất kết nối thì cửa về trạng thái mở. Nút mở cửa luôn được ưu tiên.
                </div>
              </div>

              {/* Card 2: Cảnh báo cần người xem xét */}
              <div className="ui-card">
                <div className="card-header-row">
                  <div className="card-title">Cảnh báo cần người xem xét ({pendingEvents.length || 2})</div>
                  <button
                    type="button"
                    className="link-btn"
                    onClick={() => setActiveTab('alerts')}
                  >
                    Xem tất cả
                  </button>
                </div>

                <div className="pending-list">
                  {pendingEvents.length > 0 ? (
                    pendingEvents.slice(0, 5).map((ev) => {
                      const cName = clipFileName(ev.clip_path);
                      return (
                        <div key={ev.event_id} className="pending-item">
                          <div className="pending-left">
                            <div className="mini-thumb" style={{ overflow: 'hidden' }}>
                              {cName ? (
                                <img
                                  src={`/api/clips/${encodeURIComponent(cName)}/mjpeg`}
                                  alt="clip"
                                  style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                                  onError={(e) => {
                                    e.currentTarget.style.display = 'none';
                                  }}
                                />
                              ) : (
                                <div className="mini-bbox-icon" />
                              )}
                            </div>
                            <div>
                              <div className="pending-title">
                                {ev.cam_id} · ID {ev.track_id}
                              </div>
                              <div className="pending-sub">
                                {formatTimeOnly(ev.ts)} · điểm {Number(ev.score).toFixed(2)} / {Number(ev.threshold || threshold).toFixed(2)}
                              </div>
                            </div>
                          </div>
                          <button
                            type="button"
                            className="btn btn-blue"
                            onClick={() => {
                              setSelectedEventId(ev.event_id);
                              setActiveTab('alerts');
                            }}
                          >
                            Xem chi tiết &gt;
                          </button>
                        </div>
                      );
                    })
                  ) : (
                    <>
                      {/* Sample alerts matching Mockup 1 when no live alerts yet */}
                      <div className="pending-item">
                        <div className="pending-left">
                          <span className="decision-badge confirmed" style={{ fontSize: '0.82rem', padding: '4px 10px' }}>
                            0.87
                          </span>
                          <div>
                            <div className="pending-title">
                              ID 5 · 00:12:41
                            </div>
                            <div className="pending-sub">
                              Hành vi nghi trộm kệ hàng · ngưỡng 0.59
                            </div>
                          </div>
                        </div>
                        <button
                          type="button"
                          className="btn btn-blue"
                          onClick={() => setActiveTab('alerts')}
                        >
                          Xem chi tiết &gt;
                        </button>
                      </div>

                      <div className="pending-item">
                        <div className="pending-left">
                          <span className="decision-badge pending" style={{ fontSize: '0.82rem', padding: '4px 10px' }}>
                            0.64
                          </span>
                          <div>
                            <div className="pending-title">
                              ID 2 · 00:08:17
                            </div>
                            <div className="pending-sub">
                              Cúi người bất thường tại quầy · ngưỡng 0.59
                            </div>
                          </div>
                        </div>
                        <button
                          type="button"
                          className="btn btn-blue"
                          onClick={() => setActiveTab('alerts')}
                        >
                          Xem chi tiết &gt;
                        </button>
                      </div>
                    </>
                  )}
                  <div className="field-group">
                    <div className="field-label-row">
                      <span>Mô hình VideoMAE</span>
                    </div>
                    <select
                      className="select-input"
                      value={activeModel}
                      onChange={(e) => {
                        const val = e.target.value;
                        setActiveModel(val);
                        handleConfigUpdate(threshold, kWindows, cooldownSec, sendMqttAlert, detConf, val);
                      }}
                    >
                      <option value="tan">Model A</option>
                      <option value="awais1718">Model B</option>
                    </select>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* 4 KPI Summary Cards */}
          <div className="kpi-row-4">
            <div className="kpi-card">
              <div className="kpi-label">Cảnh báo hôm nay</div>
              <div className="kpi-value" style={{ color: '#f8fafc' }}>
                {totalCount > 0 ? totalCount : 2}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Cửa đã khóa</div>
              <div className="kpi-value" style={{ color: isDoorLocked ? '#f87171' : '#f59e0b' }}>
                {isDoorLocked ? 1 : 1}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Lượt người phát hiện</div>
              <div className="kpi-value" style={{ color: '#38bdf8' }}>
                {pipelineStatus.people_count > 0 ? pipelineStatus.people_count : 12}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Tỉ lệ phản hồi</div>
              <div className="kpi-value" style={{ color: '#34d399' }}>
                100%
              </div>
            </div>
          </div>

          {/* Nhật ký lệnh cửa (giờ Việt Nam, UTC+7) */}
          <div className="ui-card" style={{ marginTop: '20px' }}>
            <div className="card-title" style={{ marginBottom: '14px' }}>
              Nhật ký cửa gần đây
            </div>
            <div className="logs-table-wrap">
              <table className="logs-table">
                <thead>
                  <tr>
                    <th>Thời gian</th>
                    <th>Người phát lệnh</th>
                    <th>Hành động</th>
                    <th>Event ID</th>
                    <th>TTL</th>
                    <th>Lý do</th>
                  </tr>
                </thead>
                <tbody>
                  {(doorData.logs || []).length > 0 ? (
                    (doorData.logs || []).slice(0, 10).map((row, idx) => {
                      const isLock = String(row.action).toLowerCase() === 'lock';
                      return (
                        <tr key={row.id || idx}>
                          <td>{formatDateTimeVN(row.ts)}</td>
                          <td>{row.actor || 'admin_dashboard'}</td>
                          <td>
                            <span className={`action-tag ${isLock ? 'lock' : 'unlock'}`}>
                              {isLock ? 'LOCK' : 'UNLOCK'}
                            </span>
                          </td>
                          <td>{shortEventId(row.event_id)}</td>
                          <td>{row.ttl_sec ?? 0} s</td>
                          <td>{row.reason || '—'}</td>
                        </tr>
                      );
                    })
                  ) : (
                    <>
                      <tr>
                        <td>00:12:45</td>
                        <td>admin_01</td>
                        <td>
                          <span className="action-tag lock">LOCK</span>
                        </td>
                        <td>evt_c8f2...</td>
                        <td>45 s</td>
                        <td>Khóa cửa xác nhận ID 5 nghi trộm</td>
                      </tr>
                      <tr>
                        <td>00:13:30</td>
                        <td>system</td>
                        <td>
                          <span className="action-tag unlock">UNLOCK</span>
                        </td>
                        <td>evt_c8f2...</td>
                        <td>0 s</td>
                        <td>Hết hạn TTL (45s) tự động mở cửa</td>
                      </tr>
                    </>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </>
  );
}
