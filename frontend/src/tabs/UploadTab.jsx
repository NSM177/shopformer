import React from 'react';
import { PRESET_VIDEOS, formatSecMMSS } from '../utils/format';

export default function UploadTab({ activeModel, analysisSpeed, cooldownSec, currentScore, currentTimeSec, detConf, durationSec, events, fileInputRef, handleConfigUpdate, handleFileUpload, handleStartPipeline, handleStopPipeline, kWindows, peakScore, pipelineStatus, progressPct, renderLineChart, scoreHistory, selectedVideoPath, sendMqttAlert, setActiveModel, setActiveTab, setAnalysisSpeed, setDetConf, setKWindows, setSelectedVideoPath, setSendMqttAlert, setThreshold, setUseDirectPort8001, streamUrl, suspiciousIntervals, threshold, uploading, useDirectPort8001 }) {
  return (
        <div className="main-grid-2col">
          {/* LEFT COLUMN */}
          <div className="left-stack">
            {/* Upload Dropzone */}
            <div
              className="upload-dropzone"
              onClick={() => fileInputRef.current?.click()}
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                const f = e.dataTransfer?.files?.[0];
                if (f) handleFileUpload(f);
              }}
            >
              <div className="upload-left">
                <div className="upload-icon-box">
                  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                    <polyline points="17 8 12 3 7 8" />
                    <line x1="12" y1="3" x2="12" y2="15" />
                  </svg>
                </div>
                <div>
                  <div style={{ fontWeight: 600, fontSize: '0.95rem', color: '#f8fafc' }}>
                    {uploading ? 'Đang tải video lên hệ thống...' : 'Kéo thả video vào đây hoặc chọn file'}
                  </div>
                  <div style={{ fontSize: '0.8rem', color: '#94a3b8', marginTop: '2px' }}>
                    Hỗ trợ mp4, avi, mov · Hoặc chọn nhanh video có sẵn trong hệ thống:
                  </div>
                  <div
                    style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', marginTop: '8px' }}
                    onClick={(e) => e.stopPropagation()}
                  >
                    {PRESET_VIDEOS.map((pv) => (
                      <button
                        key={pv.path}
                        type="button"
                        className={`filter-pill ${selectedVideoPath === pv.path ? 'active' : ''}`}
                        style={{ fontSize: '0.75rem', padding: '4px 10px' }}
                        onClick={() => {
                          setSelectedVideoPath(pv.path);
                          handleStartPipeline('file', pv.path);
                        }}
                      >
                        {pv.path.split('/').pop()}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              <button
                type="button"
                className="btn btn-blue"
                onClick={(e) => {
                  e.stopPropagation();
                  fileInputRef.current?.click();
                }}
              >
                Chọn file
              </button>
            </div>

            {/* Video Analysis Card */}
            <div className="ui-card">
              <div className="card-header-row">
                <div>
                  <div className="card-title">
                    {pipelineStatus.source_name || selectedVideoPath.split('/').pop()}
                  </div>
                  <div className="card-subtitle">
                    {pipelineStatus.running
                      ? `Đang phân tích · ${pipelineStatus.cam_id || 'cam_01'} · ${Number(pipelineStatus.fps || 0).toFixed(1)} FPS`
                      : `Trạng thái: ${pipelineStatus.state || 'IDLE'} · ${pipelineStatus.cam_id || 'cam_01'}`}
                  </div>
                </div>

                <div className="controls-group">
                  <div className="segmented-group">
                    <button
                      type="button"
                      className={`seg-btn ${analysisSpeed === 'realtime' && pipelineStatus.running ? 'active' : ''}`}
                      onClick={() => {
                        setAnalysisSpeed('realtime');
                        handleStartPipeline('file', selectedVideoPath, true);
                      }}
                    >
                      Thời gian thực
                    </button>
                    <button
                      type="button"
                      className={`seg-btn ${analysisSpeed === 'fast' && pipelineStatus.running ? 'active' : ''}`}
                      onClick={() => {
                        setAnalysisSpeed('fast');
                        handleStartPipeline('file', selectedVideoPath, false);
                      }}
                    >
                      Nhanh
                    </button>
                  </div>
                  <button
                    type="button"
                    className="btn btn-stop"
                    onClick={() => {
                      setAnalysisSpeed('stopped');
                      handleStopPipeline();
                    }}
                  >
                    Dừng
                  </button>
                </div>
              </div>

              <div className="video-viewport">
                <div className="viewport-top-bar">
                  <span style={{ fontWeight: 600 }}>
                    {formatSecMMSS(currentTimeSec)} / {formatSecMMSS(durationSec)}
                  </span>
                  <span style={{ color: '#94a3b8' }}>
                    Điểm hiện tại: <strong style={{ color: currentScore >= threshold ? '#f87171' : '#34d399' }}>{Number(currentScore).toFixed(2)}</strong>
                  </span>
                </div>
                <div className="viewport-stage">
                  {pipelineStatus.running ? (
                    <img
                      src={streamUrl}
                      alt="Video đang phân tích"
                      className="live-stream-img"
                      onError={() => {
                        if (!useDirectPort8001) setUseDirectPort8001(true);
                      }}
                    />
                  ) : (
                    <div style={{ textAlign: 'center', padding: '48px 24px' }}>
                      <div style={{ fontSize: '0.95rem', color: '#cbd5e1', marginBottom: '14px' }}>
                        Chưa phát video. Bấm <strong>Thời gian thực</strong> hoặc chọn file video ở trên để bắt đầu phân tích.
                      </div>
                      <button
                        type="button"
                        className="btn btn-blue"
                        onClick={() => handleStartPipeline('file', selectedVideoPath, true)}
                      >
                        ▶ Bắt đầu phân tích ({selectedVideoPath.split('/').pop()})
                      </button>
                    </div>
                  )}
                </div>
              </div>

              {/* Real Red Anomaly Segments Timeline */}
              <div className="timeline-anomaly-bar">
                {durationSec > 0 &&
                  suspiciousIntervals.map((iv, idx) => {
                    const leftPct = Math.min(98, (iv.startSec / durationSec) * 100);
                    const widthPct = Math.max(2, ((iv.endSec - iv.startSec) / durationSec) * 100);
                    return (
                      <div
                        key={idx}
                        className="anomaly-segment"
                        style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                      />
                    );
                  })}
                <div
                  className="playhead-line"
                  style={{ left: `${Math.min(100, Math.max(0, progressPct))}%` }}
                />
              </div>
              <div className="timeline-labels">
                <span>00:00</span>
                <span>Vùng đỏ: đoạn nghi trộm</span>
                <span>{formatSecMMSS(durationSec)}</span>
              </div>

              {/* Real Progress Bar */}
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem', color: '#94a3b8' }}>
                <span>Tiến độ phân tích</span>
                <span style={{ color: '#f8fafc', fontWeight: 700 }}>{progressPct}%</span>
              </div>
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${progressPct}%` }} />
              </div>
            </div>

            {/* Bottom Chart: Điểm nghi trộm trên toàn video */}
            <div className="ui-card">
              <div className="card-header-row">
                <div className="card-title">Điểm nghi trộm trên toàn video</div>
                <div className="chart-legend">
                  <span style={{ color: '#f59e0b' }}>- - Ngưỡng {Number(threshold).toFixed(2)}</span>
                </div>
              </div>
              {renderLineChart(
                scoreHistory.map((s) => Number(s.score || 0)),
                threshold,
                true
              )}
            </div>
          </div>

          {/* RIGHT COLUMN */}
          <div className="right-stack">
            {/* Card 1: Tóm tắt kết quả */}
            <div className="ui-card">
              <div className="card-title" style={{ marginBottom: '14px' }}>
                Tóm tắt kết quả
              </div>

              <div className="kpi-row-2">
                <div className="kpi-subcard">
                  <div className="kpi-label">Số cảnh báo</div>
                  <div className="kpi-value" style={{ color: '#f87171', fontSize: '1.5rem' }}>
                    {pipelineStatus?.summary?.total_alerts ?? events.length}
                  </div>
                </div>
                <div className="kpi-subcard">
                  <div className="kpi-label">Điểm cao nhất</div>
                  <div className="kpi-value" style={{ color: '#f8fafc', fontSize: '1.5rem' }}>
                    {Number(peakScore).toFixed(2)}
                  </div>
                </div>
              </div>

              <div style={{ fontSize: '0.84rem', color: '#94a3b8', marginBottom: '10px' }}>
                Các thời điểm nghi vấn ({suspiciousIntervals.length})
              </div>

              <div className="pending-list" style={{ marginBottom: '16px' }}>
                {suspiciousIntervals.length === 0 ? (
                  <div style={{ fontSize: '0.82rem', color: '#64748b', padding: '10px 4px' }}>
                    Chưa phát hiện đoạn vượt ngưỡng {Number(threshold).toFixed(2)} trong phiên phân tích hiện tại.
                  </div>
                ) : (
                  suspiciousIntervals.map((iv, idx) => (
                    <div key={idx} className="pending-item">
                      <div>
                        <div className="pending-title">
                          {formatSecMMSS(iv.startSec)} – {formatSecMMSS(iv.endSec)}
                        </div>
                        <div className="pending-sub">
                          ID {iv.trackId} · điểm {Number(iv.maxScore).toFixed(2)}
                        </div>
                      </div>
                      <button
                        type="button"
                        className="btn btn-blue"
                        onClick={() => setActiveTab('alerts')}
                      >
                        Xem đoạn
                      </button>
                    </div>
                  ))
                )}
              </div>

              <div className="amber-note-box">
                Đây là kết quả tham khảo của model. Cần người xem lại clip trước khi kết luận.
              </div>
            </div>

            {/* Card 2: Cấu hình phân tích */}
            <div className="ui-card">
              <div className="card-title" style={{ marginBottom: '16px' }}>
                Cấu hình phân tích
              </div>

              <div className="field-group" style={{ marginBottom: '16px' }}>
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

              <div className="field-group" style={{ marginBottom: '16px' }}>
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

              <div className="field-group" style={{ marginBottom: '16px' }}>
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

              <div className="field-group" style={{ marginBottom: '16px' }}>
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

              <div className="field-group">
                <div className="field-label-row">
                  <span>Gửi cảnh báo lên dashboard (MQTT)</span>
                </div>
                <select
                  className="select-input"
                  value={sendMqttAlert}
                  onChange={(e) => {
                    const val = e.target.value;
                    setSendMqttAlert(val);
                    handleConfigUpdate(threshold, kWindows, cooldownSec, val, detConf);
                  }}
                >
                  <option value="yes">Có</option>
                  <option value="no">Không</option>
                </select>
              </div>
            </div>
          </div>
        </div>
  );
}
