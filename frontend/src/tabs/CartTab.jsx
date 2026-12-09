import React, { useState, useRef, useMemo } from 'react';
import { playEmptyCartSound } from '../utils/alertAudio';

export default function CartTab({ cartStatus, useDirectPort8001 }) {
  const cartVideoInputRef = useRef(null);
  const cartImageInputRef = useRef(null);

  const [cartConf, setCartConf] = useState(0.26);
  const [cartStreamNonce, setCartStreamNonce] = useState(() => Date.now());
  const [cartRtspUrl, setCartRtspUrl] = useState('http://host.docker.internal:8554/stream.mjpg');
  const [cartImageResult, setCartImageResult] = useState(null);
  const [cartBusy, setCartBusy] = useState(false);


  const cartStreamUrl = useMemo(() => {
    const host = window.location.hostname || 'localhost';
    if (useDirectPort8001) {
      return `http://${host}:8001/stream/cart.mjpg?t=${cartStreamNonce}`;
    }
    return `/api/pipeline/stream/cart.mjpg?t=${cartStreamNonce}`;
  }, [cartStreamNonce, useDirectPort8001]);

  async function handleStartCart(typeToUse, customPath) {
    setCartImageResult(null);
    setCartBusy(true);
    try {
      const res = await fetch('/api/pipeline/cart/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          type: typeToUse,
          path: customPath || null,
          index: 'auto',
          url: cartRtspUrl,
          pace: true,
          loop: true,
        }),
      });
      if (res.ok) {
        setCartStreamNonce(Date.now());
      } else {
        const err = await res.json().catch(() => ({}));
        window.alert(`Không thể bật luồng giỏ hàng: ${err.detail || res.status}`);
      }
    } catch (e) {
      window.alert(`Lỗi kết nối luồng giỏ hàng: ${e}`);
    } finally {
      setCartBusy(false);
    }
  }

  async function handleStopCart() {
    try {
      await fetch('/api/pipeline/cart/stop', { method: 'POST' });
    } catch (_e) {}
  }

  async function handleCartConfigUpdate(newConf) {
    try {
      await fetch('/api/pipeline/cart/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ conf_threshold: Number(newConf) }),
      });
    } catch (_e) {}
  }

  async function handleCartVideoUpload(file) {
    if (!file) return;
    setCartBusy(true);
    try {
      const fd = new FormData();
      fd.append('file', file);
      const upRes = await fetch('/api/pipeline/upload', { method: 'POST', body: fd });
      if (upRes.ok) {
        const data = await upRes.json();
        await handleStartCart('file', data.path);
      } else {
        const err = await upRes.json().catch(() => ({}));
        window.alert(`Tải video thất bại: ${err.detail || upRes.status}`);
      }
    } catch (e) {
      window.alert(`Lỗi tải video: ${e}`);
    } finally {
      setCartBusy(false);
    }
  }

  async function handleCartImageUpload(file) {
    if (!file) return;
    setCartBusy(true);
    try {
      await handleStopCart();
      const fd = new FormData();
      fd.append('file', file);
      const res = await fetch('/api/pipeline/cart/detect_image', { method: 'POST', body: fd });
      if (res.ok) {
        const data = await res.json();
        setCartImageResult(data);
        if (data.is_empty) playEmptyCartSound();
      } else {
        const err = await res.json().catch(() => ({}));
        window.alert(`Kiểm tra ảnh thất bại: ${err.detail || res.status}`);
      }
    } catch (e) {
      window.alert(`Lỗi kiểm tra ảnh: ${e}`);
    } finally {
      setCartBusy(false);
    }
  }

  return (
        <div className="main-grid-2col">
          <input
            ref={cartVideoInputRef}
            type="file"
            accept=".mp4,.avi,.mov,.mkv,video/*"
            style={{ display: 'none' }}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleCartVideoUpload(f);
              e.target.value = '';
            }}
          />
          <input
            ref={cartImageInputRef}
            type="file"
            accept=".jpg,.jpeg,.png,.webp,image/*"
            style={{ display: 'none' }}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleCartImageUpload(f);
              e.target.value = '';
            }}
          />

          {/* LEFT COLUMN: Video / Image Viewer */}
          <div className="left-stack">
            <div className="ui-card">
              <div className="card-header-row">
                <div className="card-title">Luồng nhận diện giỏ hàng trống (best.pt)</div>
                <div className="controls-group">
                  <button
                    type="button"
                    className="btn btn-start"
                    disabled={cartBusy}
                    onClick={() => handleStartCart('webcam')}
                  >
                    Webcam
                  </button>
                  <button
                    type="button"
                    className="btn btn-outline"
                    disabled={cartBusy}
                    onClick={() => cartVideoInputRef.current?.click()}
                  >
                    Tải video
                  </button>
                  <button
                    type="button"
                    className="btn btn-blue"
                    disabled={cartBusy}
                    onClick={() => cartImageInputRef.current?.click()}
                  >
                    Kiểm tra 1 ảnh
                  </button>
                  <button
                    type="button"
                    className="btn btn-stop"
                    onClick={handleStopCart}
                  >
                    Dừng
                  </button>
                </div>
              </div>

              <div className="video-viewport">
                <div className="viewport-top-bar">
                  <div className="live-indicator">
                    <span
                      className={`dot ${
                        cartStatus.running
                          ? cartStatus.is_empty
                            ? 'red'
                            : 'green'
                          : 'amber'
                      }`}
                    />
                    <span>
                      {cartStatus.running
                        ? cartStatus.is_empty
                          ? `PHÁT HIỆN HẾT HÀNG (${cartStatus.empty_count})`
                          : 'ĐANG GIÁM SÁT · CÓ HÀNG'
                        : cartImageResult
                        ? 'KẾT QUẢ KIỂM TRA ẢNH'
                        : 'CHỜ LUỒNG GIỎ HÀNG'}
                    </span>
                  </div>
                  <div style={{ color: '#94a3b8', fontSize: '0.8rem' }}>
                    {cartStatus.running
                      ? `${cartStatus.source_name || 'stream'} · ${Number(cartStatus.fps || 0).toFixed(1)} FPS · ${Number(cartStatus.inf_ms || 0).toFixed(0)} ms`
                      : cartImageResult
                      ? `Suy luận: ${cartImageResult.inf_ms} ms`
                      : 'Model: best.pt (empty_shelf)'}
                  </div>
                </div>

                <div className="viewport-stage">
                  {cartImageResult?.image_b64 ? (
                    <img
                      src={cartImageResult.image_b64}
                      alt="Cart detection result"
                      className="live-stream-img"
                    />
                  ) : cartStatus.running ? (
                    <img
                      src={cartStreamUrl}
                      alt="Cart live stream"
                      className="live-stream-img"
                    />
                  ) : (
                    <div
                      style={{
                        display: 'flex',
                        flexDirection: 'column',
                        alignItems: 'center',
                        justifyContent: 'center',
                        gap: '14px',
                        padding: '32px 24px',
                        textAlign: 'center',
                      }}
                    >
                      <div
                        style={{
                          width: '56px',
                          height: '56px',
                          borderRadius: '14px',
                          background: 'rgba(59, 130, 246, 0.12)',
                          border: '1px solid rgba(59, 130, 246, 0.25)',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          fontSize: '1.5rem',
                        }}
                      >
                        🛒
                      </div>
                      <div style={{ color: '#cbd5e1', fontSize: '0.94rem', maxWidth: '420px', lineHeight: 1.5 }}>
                        Chọn <strong>Webcam</strong>, <strong>Tải video</strong>, <strong>Kiểm tra 1 ảnh</strong> hoặc nhập link camera bên dưới để chạy model <code>best.pt</code>.
                      </div>
                      <button
                        type="button"
                        className="btn btn-blue"
                        style={{ padding: '10px 22px', fontSize: '0.92rem' }}
                        onClick={() => handleStartCart('webcam')}
                      >
                        ▶ Bắt đầu từ Camera / Webcam
                      </button>
                    </div>
                  )}
                </div>
              </div>

              <div style={{ display: 'flex', gap: '10px', marginTop: '14px', alignItems: 'center' }}>
                <input
                  type="text"
                  className="text-input"
                  style={{ flex: 1 }}
                  value={cartRtspUrl}
                  onChange={(e) => setCartRtspUrl(e.target.value)}
                  placeholder="http://192.168.1.13:8554/stream.mjpg hoặc http://host.docker.internal:8554/stream.mjpg"
                />
                <button
                  type="button"
                  className="btn btn-blue"
                  disabled={cartBusy}
                  onClick={() => handleStartCart('rtsp')}
                >
                  Kết nối RTSP/HTTP
                </button>
              </div>

              {cartStatus.error && (
                <div style={{ marginTop: '10px', color: '#f59e0b', fontSize: '0.84rem' }}>
                  ⚠ {cartStatus.error}
                </div>
              )}
            </div>
          </div>

          {/* RIGHT COLUMN: Status & Threshold Config */}
          <div className="right-stack">
            <div className="ui-card">
              <div className="card-title" style={{ marginBottom: '12px' }}>
                Trạng thái giỏ hàng
              </div>

              {(() => {
                const isEmpty = cartImageResult ? cartImageResult.is_empty : cartStatus.is_empty;
                const count = cartImageResult ? cartImageResult.empty_count : cartStatus.empty_count;
                const maxConf = cartImageResult ? cartImageResult.max_conf : cartStatus.max_conf;
                const dets = cartImageResult ? cartImageResult.detections : cartStatus.detections || [];
                const infMs = cartImageResult ? cartImageResult.inf_ms : cartStatus.inf_ms;

                return (
                  <>
                    <div
                      style={{
                        padding: '14px 16px',
                        borderRadius: '10px',
                        marginBottom: '14px',
                        background: isEmpty ? 'rgba(239, 68, 68, 0.14)' : 'rgba(34, 197, 94, 0.14)',
                        border: `1px solid ${isEmpty ? 'rgba(239, 68, 68, 0.4)' : 'rgba(34, 197, 94, 0.4)'}`,
                        color: isEmpty ? '#fca5a5' : '#86efac',
                        fontWeight: 700,
                        fontSize: '1.05rem',
                        textAlign: 'center',
                      }}
                    >
                      {isEmpty ? `📦 HẾT HÀNG — BÁO NHÂN VIÊN BỔ SUNG (${count} vùng)` : '✓ CÓ HÀNG / BÌNH THƯỜNG'}
                    </div>

                    <div className="kpi-row-4" style={{ gridTemplateColumns: 'repeat(2, 1fr)', marginBottom: '14px' }}>
                      <div className="kpi-card">
                        <div className="kpi-label">Số vùng trống</div>
                        <div className="kpi-value">{count ?? 0}</div>
                      </div>
                      <div className="kpi-card">
                        <div className="kpi-label">Độ tin cậy cao nhất</div>
                        <div className="kpi-value">{Number(maxConf || 0).toFixed(2)}</div>
                      </div>
                      <div className="kpi-card">
                        <div className="kpi-label">Tốc độ xử lý</div>
                        <div className="kpi-value">{Number(infMs || 0).toFixed(0)} ms</div>
                      </div>
                      <div className="kpi-card">
                        <div className="kpi-label">FPS luồng</div>
                        <div className="kpi-value">{Number(cartStatus.fps || 0).toFixed(1)}</div>
                      </div>
                    </div>

                    <div className="field-group" style={{ marginBottom: '14px' }}>
                      <div className="field-label-row">
                        <span>Ngưỡng tin cậy phát hiện trống</span>
                        <span className="mono">{cartConf.toFixed(2)}</span>
                      </div>
                      <input
                        type="range"
                        min="0.05"
                        max="0.95"
                        step="0.05"
                        value={cartConf}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          setCartConf(v);
                          handleCartConfigUpdate(v);
                        }}
                      />
                    </div>

                    <div style={{ fontSize: '0.82rem', color: '#94a3b8', marginBottom: '6px' }}>
                      Chi tiết vùng phát hiện ({dets.length}):
                    </div>
                    {dets.length === 0 ? (
                      <div style={{ fontSize: '0.82rem', color: '#64748b' }}>
                        Không phát hiện vùng giỏ/kệ trống nào ở khung hình hiện tại.
                      </div>
                    ) : (
                      <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', maxHeight: '180px', overflowY: 'auto' }}>
                        {dets.map((d, i) => (
                          <div
                            key={i}
                            style={{
                              display: 'flex',
                              justifyContent: 'space-between',
                              padding: '6px 10px',
                              borderRadius: '6px',
                              background: 'rgba(15, 23, 42, 0.7)',
                              fontSize: '0.8rem',
                              color: '#e2e8f0',
                            }}
                          >
                            <span>#{i + 1} · {d.label} [{d.bbox?.join(', ')}]</span>
                            <span className="mono" style={{ color: '#fb923c' }}>{Number(d.conf).toFixed(2)}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </>
                );
              })()}
            </div>
          </div>
        </div>
  );
}
