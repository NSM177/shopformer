import React from 'react';
import { clipFileName, formatTimeOnly } from '../utils/format';

export default function MobileTab({ currentScore, handleDecision, handleDoorCommand, isDoorLocked, pipelineStatus, remainingTtl, selectedEvent, streamUrl, threshold }) {
  return (
        <div className="mobile-frame-wrapper">
          <div className="mobile-notch" />
          <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', marginBottom: '16px' }}>
            <div>
              <h2 style={{ fontSize: '1.35rem', fontWeight: 700, color: '#f8fafc' }}>
                Cảnh báo nghi trộm
              </h2>
              <div style={{ fontSize: '0.86rem', color: '#94a3b8', marginTop: '2px' }}>
                Cửa hàng 01 · {selectedEvent ? formatTimeOnly(selectedEvent.ts) : '00:12:41'}
              </div>
            </div>
            <span className="decision-badge pending" style={{ fontSize: '0.82rem', padding: '6px 14px' }}>
              {selectedEvent
                ? selectedEvent.decision === 'confirmed'
                  ? 'Đã xác nhận'
                  : selectedEvent.decision === 'ignored'
                  ? 'Đã bỏ qua'
                  : 'Chờ xem'
                : 'Chờ xem'}
            </span>
          </div>

          {/* Mobile Video Card */}
          <div className="video-viewport" style={{ borderRadius: '16px', marginBottom: '16px' }}>
            <div className="viewport-stage" style={{ minHeight: '230px' }}>
              {selectedEvent && clipFileName(selectedEvent.clip_path) ? (
                <video
                  controls
                  preload="metadata"
                  className="live-stream-img"
                  src={`/api/clips/${encodeURIComponent(clipFileName(selectedEvent.clip_path))}/webm`}
                />
              ) : pipelineStatus.running ? (
                <img src={streamUrl} alt="Live mobile stream" className="live-stream-img" />
              ) : (
                <div className="mock-scene" style={{ height: '230px' }}>
                  <div className="person-bbox suspect" style={{ width: '84px', height: '190px' }}>
                    <span className="bbox-tag suspect" style={{ fontSize: '0.7rem' }}>ID 5 · 0.87</span>
                    <div className="silhouette-head" style={{ width: '32px', height: '32px' }} />
                    <div className="silhouette-body" style={{ width: '50px', height: '110px' }} />
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* 2 Side-by-side KPI Cards */}
          <div className="kpi-row-2" style={{ marginBottom: '16px' }}>
            <div className="ui-card" style={{ padding: '14px 16px' }}>
              <div className="kpi-label">Điểm / Ngưỡng</div>
              <div style={{ fontSize: '1.25rem', fontWeight: 700, color: '#f87171' }}>
                {Number(selectedEvent ? selectedEvent.score : (currentScore > 0 ? currentScore : 0.87)).toFixed(2)} /{' '}
                {Number(selectedEvent?.threshold || threshold).toFixed(2)}
              </div>
            </div>
            <div className="ui-card" style={{ padding: '14px 16px' }}>
              <div className="kpi-label">Camera</div>
              <div style={{ fontSize: '1.2rem', fontWeight: 700, color: '#f8fafc' }}>
                {selectedEvent
                  ? `${selectedEvent.cam_id} · ID ${selectedEvent.track_id}`
                  : `${pipelineStatus.cam_id || 'cam_01'} · ID 5`}
              </div>
            </div>
          </div>

          {/* Door Status Card */}
          <div className="ui-card" style={{ marginBottom: '24px' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '10px' }}>
              <span style={{ fontSize: '1.05rem', fontWeight: 700 }}>Cửa ra vào</span>
              <span className={`door-badge ${isDoorLocked ? 'locked' : 'unlocked'}`} style={{ marginBottom: 0 }}>
                {isDoorLocked ? `🔒 ĐANG KHÓA (${remainingTtl}s)` : '🔓 ĐANG MỞ (0°)'}
              </span>
            </div>
            <div style={{ fontSize: '0.85rem', color: '#94a3b8', lineHeight: 1.5 }}>
              Khóa luôn có thời hạn 45 giây rồi tự mở. Nút mở cửa luôn ưu tiên.
            </div>
          </div>

          {/* Mobile Sticky Bottom Buttons */}
          <button
            type="button"
            className="btn-red-full"
            style={{ padding: '16px', fontSize: '1.05rem', borderRadius: '14px', marginBottom: '12px' }}
            onClick={() =>
              handleDoorCommand(
                'lock',
                `Mobile admin khóa cửa (${selectedEvent?.cam_id || 'cam_01'})`,
                selectedEvent?.event_id,
                45
              )
            }
          >
            Khóa cửa 45 giây
          </button>

          <div className="kpi-row-2" style={{ marginBottom: 0 }}>
            <button
              type="button"
              className="btn-green-full"
              style={{ marginBottom: 0, padding: '15px', fontSize: '1rem', borderRadius: '14px' }}
              onClick={() => handleDoorCommand('unlock', 'Mobile admin mở cửa', selectedEvent?.event_id, 0)}
            >
              Mở cửa
            </button>
            <button
              type="button"
              className="btn btn-outline"
              style={{ padding: '15px', fontSize: '1rem', borderRadius: '14px', width: '100%' }}
              onClick={() => selectedEvent && handleDecision(selectedEvent, 'ignored')}
            >
              Bỏ qua
            </button>
          </div>
        </div>
  );
}
