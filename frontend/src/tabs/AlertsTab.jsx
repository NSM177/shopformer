import React from 'react';
import { clipFileName, formatDateTimeVN, formatSecMMSS, formatTimeOnly, shortEventId } from '../utils/format';

export default function AlertsTab({ alertFilter, clipTime, confirmedEvents, events, filteredAlertEvents, handleDecision, handleDoorCommand, lockReason, pendingEvents, selectedEvent, setAlertFilter, setClipTime, setLockReason, setSelectedEventId, setShowInlineConfirm, setShowResetModal, showInlineConfirm, threshold, totalCount, videoClipRef }) {
  return (
        <div className="alerts-grid-2col">
          {/* Left Alert List Sidebar */}
          <div>
            <div className="filter-pills">
              <button
                type="button"
                className={`filter-pill ${alertFilter === 'all' ? 'active' : ''}`}
                onClick={() => setAlertFilter('all')}
              >
                Tất cả {totalCount}
              </button>
              <button
                type="button"
                className={`filter-pill ${alertFilter === 'pending' ? 'active' : ''}`}
                onClick={() => setAlertFilter('pending')}
              >
                Chờ xem xét {pendingEvents.length}
              </button>
              <button
                type="button"
                className={`filter-pill ${alertFilter === 'confirmed' ? 'active' : ''}`}
                onClick={() => setAlertFilter('confirmed')}
              >
                Đã xác nhận {confirmedEvents.length}
              </button>
            </div>

            {filteredAlertEvents.length === 0 ? (
              <div className="ui-card" style={{ color: '#64748b', fontSize: '0.86rem' }}>
                Không có cảnh báo nào trong danh mục này.
              </div>
            ) : (
              filteredAlertEvents.map((ev) => {
                const isSelected = selectedEvent?.event_id === ev.event_id;
                const dec = ev.decision || 'pending';
                const badgeLabel =
                  dec === 'confirmed' ? 'Xác nhận' : dec === 'ignored' ? 'Đã bỏ qua' : 'Chờ xem';
                const cName = clipFileName(ev.clip_path);
                return (
                  <div
                    key={ev.event_id}
                    className={`alert-list-card ${isSelected ? 'selected' : ''}`}
                    onClick={() => setSelectedEventId(ev.event_id)}
                  >
                    <div className="pending-left">
                      <div className="mini-thumb" style={{ overflow: 'hidden' }}>
                        {cName ? (
                          <img
                            src={`/api/clips/${encodeURIComponent(cName)}/mjpeg`}
                            alt="clip"
                            style={{ width: '100%', height: '100%', objectFit: 'cover' }}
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
                          {formatTimeOnly(ev.ts)} · {Number(ev.score).toFixed(2)}
                        </div>
                      </div>
                    </div>
                    <span className={`decision-badge ${dec}`}>{badgeLabel}</span>
                  </div>
                );
              })
            )}

            {events.length > 0 && (
              <button
                type="button"
                className="btn btn-outline"
                style={{ width: '100%', marginTop: '8px', fontSize: '0.8rem' }}
                onClick={() => setShowResetModal(true)}
              >
                Xóa tất cả sự kiện
              </button>
            )}
          </div>

          {/* Right Alert Detail View */}
          <div className="right-stack">
            {!selectedEvent ? (
              <div className="ui-card" style={{ padding: '48px 24px', textAlign: 'center', color: '#94a3b8' }}>
                Chưa có sự kiện cảnh báo nào được chọn. Hãy chạy phân tích video ở tab <strong>Giám sát</strong> hoặc <strong>Phân tích video</strong> để nhận cảnh báo thực tế từ mô hình VideoMAE.
              </div>
            ) : (
              <>
                {/* Clip Player Card */}
                <div className="ui-card">
                  <div className="card-header-row">
                    <div className="card-title">
                      Clip cảnh báo · {selectedEvent.cam_id} · ID {selectedEvent.track_id}
                    </div>
                    <div style={{ fontSize: '0.84rem', color: '#94a3b8' }}>
                      {formatDateTimeVN(selectedEvent.ts)} (UTC+7)
                    </div>
                  </div>

                  <div className="video-viewport">
                    <div className="viewport-stage" style={{ minHeight: '350px' }}>
                      {clipFileName(selectedEvent.clip_path) ? (
                        <video
                          ref={videoClipRef}
                          key={selectedEvent.event_id}
                          controls
                          preload="metadata"
                          className="live-stream-img"
                          src={`/api/clips/${encodeURIComponent(clipFileName(selectedEvent.clip_path))}/webm`}
                          onTimeUpdate={(e) =>
                            setClipTime({
                              current: e.currentTarget.currentTime || 0,
                              duration: e.currentTarget.duration || 5,
                            })
                          }
                        />
                      ) : (
                        <div style={{ color: '#64748b', fontSize: '0.9rem' }}>
                          Không tìm thấy file video clip cho sự kiện này.
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Playback scrubber bar */}
                  <div style={{ display: 'flex', alignItems: 'center', gap: '14px', marginTop: '14px' }}>
                    <button
                      type="button"
                      className="btn btn-blue"
                      style={{ width: '40px', height: '40px', padding: 0, borderRadius: '10px' }}
                      onClick={() => {
                        if (videoClipRef.current) {
                          if (videoClipRef.current.paused) videoClipRef.current.play();
                          else videoClipRef.current.pause();
                        }
                      }}
                    >
                      ▶
                    </button>
                    <div style={{ flex: 1 }}>
                      <div className="progress-track" style={{ height: '8px' }}>
                        <div
                          className="progress-fill"
                          style={{
                            width: `${Math.min(
                              100,
                              (clipTime.current / Math.max(1, clipTime.duration)) * 100
                            )}%`,
                          }}
                        />
                      </div>
                      <div
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          fontSize: '0.76rem',
                          color: '#94a3b8',
                          marginTop: '5px',
                        }}
                      >
                        <span>{formatSecMMSS(clipTime.current)}</span>
                        <span>{formatSecMMSS(clipTime.duration)}</span>
                      </div>
                    </div>
                  </div>
                </div>

                {/* 4-Column Metadata Strip */}
                <div className="alert-meta-strip">
                  <div>
                    <div className="kpi-label">Điểm / Ngưỡng</div>
                    <div style={{ fontSize: '1.15rem', fontWeight: 700, color: '#f87171' }}>
                      {Number(selectedEvent.score).toFixed(2)} / {Number(selectedEvent.threshold || threshold).toFixed(2)}
                    </div>
                  </div>
                  <div>
                    <div className="kpi-label">Camera / Track ID</div>
                    <div style={{ fontSize: '1.02rem', fontWeight: 700, color: '#f8fafc' }}>
                      {selectedEvent.cam_id} · ID {selectedEvent.track_id}
                    </div>
                  </div>
                  <div>
                    <div className="kpi-label">Event ID</div>
                    <div style={{ fontSize: '0.96rem', fontWeight: 700, color: '#f8fafc' }}>
                      {shortEventId(selectedEvent.event_id)}
                    </div>
                  </div>
                  <div>
                    <div className="kpi-label">Trạng thái</div>
                    <div
                      style={{
                        fontSize: '0.98rem',
                        fontWeight: 700,
                        color:
                          selectedEvent.decision === 'confirmed'
                            ? '#f87171'
                            : selectedEvent.decision === 'ignored'
                            ? '#94a3b8'
                            : '#fbbf24',
                      }}
                    >
                      {selectedEvent.decision === 'confirmed'
                        ? 'Đã xác nhận'
                        : selectedEvent.decision === 'ignored'
                        ? 'Đã bỏ qua'
                        : 'Chờ xem xét'}
                    </div>
                  </div>
                </div>

                {/* Quyết định của admin Card */}
                <div className="ui-card">
                  <div className="card-title" style={{ marginBottom: '14px' }}>
                    Cảnh báo cần người xem xét · Quyết định của admin
                  </div>

                  <div className="controls-group" style={{ marginBottom: '12px' }}>
                    <button
                      type="button"
                      className="btn btn-red"
                      onClick={() => handleDecision(selectedEvent, 'confirmed')}
                    >
                      Xác nhận (cần xử lý)
                    </button>
                    <button
                      type="button"
                      className="btn btn-outline"
                      onClick={() => handleDecision(selectedEvent, 'ignored')}
                    >
                      Bỏ qua (báo nhầm)
                    </button>
                    <button
                      type="button"
                      className="btn btn-amber"
                      onClick={() => setShowInlineConfirm(true)}
                    >
                      Khóa cửa 45 giây
                    </button>
                  </div>

                  <div style={{ fontSize: '0.82rem', color: '#94a3b8' }}>
                    Chỉ admin mới khóa được cửa. Mỗi lần khóa đều có hộp xác nhận bên dưới và được ghi vào nhật ký.
                  </div>

                  {showInlineConfirm && (
                    <div className="confirm-lock-box">
                      <div style={{ fontSize: '0.98rem', fontWeight: 700, color: '#f8fafc', marginBottom: '8px' }}>
                        Xác nhận khóa cửa ra vào?
                      </div>
                      <div style={{ fontSize: '0.84rem', color: '#cbd5e1', marginBottom: '14px' }}>
                        Cửa sẽ khóa trong 45 giây rồi tự mở. Bạn có thể bấm Mở cửa bất cứ lúc nào. Hãy chắc chắn có người ở gần cửa để xử lý.
                      </div>

                      <div className="field-group" style={{ marginBottom: '14px' }}>
                        <label style={{ fontSize: '0.8rem', color: '#94a3b8' }}>
                          Lý do (ghi vào nhật ký)
                        </label>
                        <input
                          type="text"
                          className="text-input"
                          value={lockReason}
                          onChange={(e) => setLockReason(e.target.value)}
                        />
                      </div>

                      <div className="controls-group">
                        <button
                          type="button"
                          className="btn btn-red"
                          onClick={() => {
                            handleDecision(selectedEvent, 'confirmed');
                            handleDoorCommand('lock', lockReason, selectedEvent.event_id, 45);
                          }}
                        >
                          Khóa cửa
                        </button>
                        <button
                          type="button"
                          className="btn btn-outline"
                          onClick={() => setShowInlineConfirm(false)}
                        >
                          Hủy
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              </>
            )}
          </div>
        </div>
  );
}
