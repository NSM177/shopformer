import React from 'react';
import { formatDateTimeVN, shortEventId } from '../utils/format';

export default function LogsTab({ doorData, handleDoorCommand, isDoorLocked, remainingTtl, setShowLockModal }) {
  return (
        <div className="left-stack">
          <div className="ui-card">
            <div className="card-header-row">
              <div>
                <div className="card-title">Trạng thái Cửa & Động cơ Servo (ESP32)</div>
                <div className="card-subtitle">
                  Fail-safe: Tự động mở khóa (Góc Servo 0°) khi hết hạn TTL hoặc mất kết nối MQTT
                </div>
              </div>
              <div className="controls-group">
                <button
                  type="button"
                  className="btn btn-start"
                  onClick={() => handleDoorCommand('unlock', 'Mở cửa ưu tiên', '', 0)}
                >
                  Mở cửa ngay (0°)
                </button>
                <button
                  type="button"
                  className="btn btn-red"
                  onClick={() => setShowLockModal(true)}
                >
                  Khóa cửa 45s (90°)
                </button>
              </div>
            </div>

            <div className={`door-badge ${isDoorLocked ? 'locked' : 'unlocked'}`} style={{ marginBottom: 0 }}>
              <span>
                {isDoorLocked
                  ? `🔒 CỬA ĐANG KHÓA (Servo 90° · TTL còn ${remainingTtl}s)`
                  : '🔓 CỬA ĐANG MỞ (Servo 0°)'}
              </span>
            </div>
          </div>

          <div className="ui-card">
            <div className="card-title" style={{ marginBottom: '14px' }}>
              Nhật ký lệnh cửa (giờ Việt Nam, UTC+7)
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
                  {(doorData.logs || []).map((row, idx) => {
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
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
  );
}
