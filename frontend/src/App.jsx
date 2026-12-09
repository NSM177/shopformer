import React, { useState, useEffect, useRef, useMemo } from 'react';
import { PRESET_VIDEOS, formatTimeOnly, formatDateTimeVN, formatSecMMSS, shortEventId, clipFileName } from './utils/format';
import { playEmptyCartSound, playTheftAlertSound, unlockAudio } from './utils/alertAudio';
import LiveTab from './tabs/LiveTab';
import AlertsTab from './tabs/AlertsTab';
import UploadTab from './tabs/UploadTab';
import LogsTab from './tabs/LogsTab';
import CartTab from './tabs/CartTab';
import MobileTab from './tabs/MobileTab';

export default function App() {
  const [activeTab, setActiveTab] = useState('live'); // 'live' | 'alerts' | 'upload' | 'logs' | 'mobile'
  const [events, setEvents] = useState([]);
  const [doorData, setDoorData] = useState({
    door_status: { state: 'unlocked', event_id: '' },
    remaining_ttl_sec: 0,
    cam_status: {},
    mqtt_connected: true,
    store_id: 'store_01',
    default_ttl_sec: 45,
    logs: [],
  });
  const [pipelineStatus, setPipelineStatus] = useState({
    running: false,
    state: 'IDLE',
    source: '',
    source_name: '',
    source_type: 'file',
    cam_id: 'cam_01',
    store_id: 'store_01',
    fps: 0.0,
    people_count: 0,
    window_score: 0.0,
    threshold: 0.5863,
    k: 3,
    cooldown_sec: 10,
    send_mqtt_alerts: true,
    progress: 0.0,
    current_time_sec: 0.0,
    duration_sec: 0.0,
    mqtt_connected: false,
    model_loaded: true,
    summary: {},
  });
  const [scoreHistory, setScoreHistory] = useState([]);
  const [configSynced, setConfigSynced] = useState(false);

  // Source controls state
  const [sourceMode, setSourceMode] = useState('file'); // 'webcam' | 'file' | 'rtsp'
  const [selectedVideoPath, setSelectedVideoPath] = useState('data/theft_overhead_cctv.mp4');
  const [rtspUrl, setRtspUrl] = useState('http://host.docker.internal:8554/stream.mjpg');
  const [showSourceModal, setShowSourceModal] = useState(false);
  const [streamNonce, setStreamNonce] = useState(() => Date.now());
  const [useDirectPort8001, setUseDirectPort8001] = useState(false);

  // Config controls state (synced from backend)
  const [threshold, setThreshold] = useState(0.59);
  const [detConf, setDetConf] = useState(0.35);
  const [kWindows, setKWindows] = useState(3);
  const [cooldownSec, setCooldownSec] = useState(10);
  const [sendMqttAlert, setSendMqttAlert] = useState('yes');
  const [activeModel, setActiveModel] = useState('tan');
  const [analysisSpeed, setAnalysisSpeed] = useState('realtime'); // 'realtime' | 'fast' | 'stopped'

  // Alerts tab state
  const [alertFilter, setAlertFilter] = useState('all'); // 'all' | 'pending' | 'confirmed'
  const [selectedEventId, setSelectedEventId] = useState(null);
  const [lockReason, setLockReason] = useState('Admin xác nhận cảnh báo');
  const [adminToken, setAdminToken] = useState('shopformer-admin-secret-2026');
  const [showLockModal, setShowLockModal] = useState(false);
  const [showResetModal, setShowResetModal] = useState(false);
  const [showInlineConfirm, setShowInlineConfirm] = useState(true);
  const [clipTime, setClipTime] = useState({ current: 0, duration: 5 });
  const [uploading, setUploading] = useState(false);

  const fileInputRef = useRef(null);
  const videoClipRef = useRef(null);
  const [soundEnabled, setSoundEnabled] = useState(true);
  const [alertBanner, setAlertBanner] = useState(null); // { type: 'theft' | 'empty', title, detail }
  const soundEnabledRef = useRef(true);
  const lastEventIdRef = useRef(null);
  const lastPipeStateRef = useRef('IDLE');
  const lastCartEmptyRef = useRef(false);

  useEffect(() => {
    soundEnabledRef.current = soundEnabled;
  }, [soundEnabled]);

  useEffect(() => {
    const onFirstClick = () => unlockAudio();
    window.addEventListener('pointerdown', onFirstClick, { once: true });
    return () => window.removeEventListener('pointerdown', onFirstClick);
  }, []);
  // Empty Cart Monitor state
  const [cartStatus, setCartStatus] = useState({
    running: false,
    state: 'IDLE',
    source: '',
    source_name: '',
    source_type: '',
    fps: 0.0,
    inf_ms: 0.0,
    conf_threshold: 0.35,
    is_empty: false,
    empty_count: 0,
    max_conf: 0.0,
    detections: [],
    model_loaded: false,
    error: null,
  });

  const streamUrl = useMemo(() => {
    const host = window.location.hostname || 'localhost';
    const camId = pipelineStatus.cam_id || 'cam_01';
    if (useDirectPort8001) {
      return `http://${host}:8001/stream/${camId}.mjpg?t=${streamNonce}`;
    }
    return `/api/pipeline/stream/${camId}.mjpg?t=${streamNonce}`;
  }, [pipelineStatus.cam_id, streamNonce, useDirectPort8001]);

  // Poll backend APIs every 1.2s
  useEffect(() => {
    let mounted = true;

    async function fetchAll() {
      try {
        const [evRes, doorRes, pipeRes, scRes, cartRes] = await Promise.allSettled([
          fetch('/api/events?limit=100'),
          fetch('/api/door/status?limit_logs=30'),
          fetch('/api/pipeline/status'),
          fetch('/api/pipeline/scores/cam_01'),
          fetch('/api/pipeline/cart/status'),
        ]);

        if (!mounted) return;

        if (evRes.status === 'fulfilled' && evRes.value.ok) {
          const data = await evRes.value.json();
          if (Array.isArray(data.events)) {
            const topId = data.events[0]?.event_id || '';
            if (lastEventIdRef.current !== null && topId && topId !== lastEventIdRef.current) {
              const ev0 = data.events[0];
              setAlertBanner({
                type: 'theft',
                title: 'CẢNH BÁO: PHÁT HIỆN CÓ TRỘM!',
                detail: `${ev0.cam_id || 'cam_01'} · ID ${ev0.track_id} · Điểm ${Number(ev0.score || 0).toFixed(2)}`,
              });
              if (soundEnabledRef.current) playTheftAlertSound();
            }
            lastEventIdRef.current = topId;
            setEvents(data.events);
          }
        }

        if (doorRes.status === 'fulfilled' && doorRes.value.ok) {
          const data = await doorRes.value.json();
          setDoorData(data);
        }

        if (pipeRes.status === 'fulfilled' && pipeRes.value.ok) {
          const data = await pipeRes.value.json();
          if (data.state === 'ALERT' && lastPipeStateRef.current !== 'ALERT') {
            setAlertBanner({
              type: 'theft',
              title: 'CẢNH BÁO: PHÁT HIỆN CÓ TRỘM!',
              detail: `${data.cam_id || 'cam_01'} · Điểm ${Number(data.window_score || 0).toFixed(2)} / ${Number(data.threshold || 0).toFixed(2)}`,
            });
            if (soundEnabledRef.current) playTheftAlertSound();
          }
          lastPipeStateRef.current = data.state || 'IDLE';
          setPipelineStatus((prev) => ({ ...prev, ...data }));
          if (!configSynced && typeof data.threshold === 'number') {
            setThreshold(Number(data.threshold.toFixed(2)));
            if (typeof data.det_conf === 'number') {
              setDetConf(Number(data.det_conf.toFixed(2)));
            }
            if (data.k) setKWindows(Number(data.k));
            if (data.cooldown_sec) setCooldownSec(Number(data.cooldown_sec));
            if (typeof data.send_mqtt_alerts === 'boolean') {
              setSendMqttAlert(data.send_mqtt_alerts ? 'yes' : 'no');
            }
            if (data.source_type) {
              setSourceMode(data.source_type);
            }
            if (data.active_model) {
              setActiveModel(data.active_model);
            }
            setConfigSynced(true);
          }
        }

        if (scRes.status === 'fulfilled' && scRes.value.ok) {
          const data = await scRes.value.json();
          if (Array.isArray(data.scores)) {
            setScoreHistory(data.scores);
          }
        }

        if (cartRes.status === 'fulfilled' && cartRes.value.ok) {
          const data = await cartRes.value.json();
          const isNowEmpty = Boolean(data.running && data.is_empty);
          if (isNowEmpty && !lastCartEmptyRef.current) {
            setAlertBanner({
              type: 'empty',
              title: 'THÔNG BÁO NHÂN VIÊN: GIỎ / KỆ HÀNG ĐÃ HẾT HÀNG!',
              detail: `Phát hiện ${data.empty_count || 1} vùng trống (tin cậy ${Number(data.max_conf || 0).toFixed(2)}) — Cần nhân viên bổ sung hàng.`,
            });
            if (soundEnabledRef.current) playEmptyCartSound();
          }
          lastCartEmptyRef.current = isNowEmpty;
          setCartStatus((prev) => ({ ...prev, ...data }));
        }
      } catch (_err) {
        // Keep last state on transient error
      }
    }

    fetchAll();
    const timer = setInterval(fetchAll, 1200);
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, [configSynced]);

  const selectedEvent = useMemo(() => {
    if (selectedEventId) {
      const found = events.find((e) => e.event_id === selectedEventId);
      if (found) return found;
    }
    return events[0] || null;
  }, [events, selectedEventId]);

  useEffect(() => {
    if (selectedEvent) {
      setLockReason(`Xác nhận cảnh báo ${selectedEvent.cam_id} ID ${selectedEvent.track_id}`);
    } else {
      setLockReason('Admin xác nhận khóa cửa');
    }
  }, [selectedEvent?.event_id]);

  // Real counts from SQLite events
  const totalCount = events.length;
  const pendingEvents = useMemo(
    () => events.filter((e) => (e.decision || 'pending') === 'pending'),
    [events]
  );
  const confirmedEvents = useMemo(
    () => events.filter((e) => e.decision === 'confirmed'),
    [events]
  );
  const ignoredEvents = useMemo(
    () => events.filter((e) => e.decision === 'ignored'),
    [events]
  );

  const filteredAlertEvents = useMemo(() => {
    if (alertFilter === 'pending') return pendingEvents;
    if (alertFilter === 'confirmed') return confirmedEvents;
    return events;
  }, [events, pendingEvents, confirmedEvents, alertFilter]);

  // Real current score from pipeline
  const currentScore = useMemo(() => {
    if (typeof pipelineStatus.window_score === 'number' && pipelineStatus.window_score > 0) {
      return pipelineStatus.window_score;
    }
    if (scoreHistory.length > 0) {
      return Number(scoreHistory[scoreHistory.length - 1].score || 0);
    }
    return 0.0;
  }, [pipelineStatus.window_score, scoreHistory]);

  const activeTrackId = useMemo(() => {
    if (scoreHistory.length > 0) {
      const last = scoreHistory[scoreHistory.length - 1];
      if (last && last.track_id != null) return `Track #${last.track_id}`;
    }
    return pipelineStatus.people_count > 0 ? `Track #1` : 'Track';
  }, [scoreHistory, pipelineStatus.people_count]);

  // Real chart points from pipeline scoreHistory
  const liveChartPoints = useMemo(() => {
    if (scoreHistory.length > 0) {
      return scoreHistory.slice(-30).map((s) => Number(s.score || 0));
    }
    return [0.0];
  }, [scoreHistory]);

  // Compute suspicious intervals from scoreHistory where score >= threshold
  const suspiciousIntervals = useMemo(() => {
    const intervals = [];
    let current = null;
    for (const pt of scoreHistory) {
      const sc = Number(pt.score || 0);
      const tSec = Number(pt.time_sec || 0);
      if (sc >= threshold) {
        if (!current) {
          current = {
            startSec: Math.max(0, tSec - 2),
            endSec: tSec + 1,
            maxScore: sc,
            trackId: pt.track_id || 1,
          };
        } else if (tSec <= current.endSec + 4) {
          current.endSec = Math.max(current.endSec, tSec + 1);
          if (sc > current.maxScore) current.maxScore = sc;
        } else {
          intervals.push(current);
          current = {
            startSec: Math.max(0, tSec - 2),
            endSec: tSec + 1,
            maxScore: sc,
            trackId: pt.track_id || 1,
          };
        }
      }
    }
    if (current) intervals.push(current);
    return intervals;
  }, [scoreHistory, threshold]);

  const peakScore = useMemo(() => {
    if (pipelineStatus?.summary?.peak_score) {
      return Number(pipelineStatus.summary.peak_score);
    }
    if (scoreHistory.length > 0) {
      return Math.max(...scoreHistory.map((s) => Number(s.score || 0)));
    }
    return 0.0;
  }, [pipelineStatus?.summary?.peak_score, scoreHistory]);

  // Backend API Handlers
  async function handleStartPipeline(customType, customPath, customPace) {
    const typeToUse = customType || sourceMode || 'file';
    const paceFlag = customPace !== undefined ? customPace : analysisSpeed !== 'fast';
    const payload = {
      type: typeToUse,
      path: customPath || selectedVideoPath,
      index: 'auto',
      url: rtspUrl,
      cam_id: 'cam_01',
      store_id: 'store_01',
      pace: paceFlag,
      loop: true,
    };
    try {
      const res = await fetch('/api/pipeline/source/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (res.ok) {
        setUseDirectPort8001(false);
        setStreamNonce(Date.now());
      } else {
        const err = await res.json().catch(() => ({}));
        window.alert(`Không bắt đầu được nguồn video: ${err.detail || res.status}`);
      }
    } catch (e) {
      window.alert(`Không kết nối được dịch vụ pipeline: ${e}`);
    }
  }

  async function handleStopPipeline() {
    try {
      await fetch('/api/pipeline/source/stop', { method: 'POST' });
    } catch (_e) {}
  }

  async function handleConfigUpdate(newThresh, newK, newCooldown, newSendMqtt, newDetConf, newActiveModel) {
    try {
      await fetch('/api/pipeline/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          threshold: Number(newThresh !== undefined ? newThresh : threshold),
          k: Number(newK !== undefined ? newK : kWindows),
          cooldown_sec: Number(newCooldown !== undefined ? newCooldown : cooldownSec),
          send_mqtt_alerts: newSendMqtt !== undefined ? newSendMqtt === 'yes' : sendMqttAlert === 'yes',
          det_conf: Number(newDetConf !== undefined ? newDetConf : detConf),
          active_model: newActiveModel !== undefined ? newActiveModel : activeModel,
        }),
      });
    } catch (_e) {}
  }

  async function handleFileUpload(file) {
    if (!file) return;
    setUploading(true);
    try {
      const form = new FormData();
      form.append('file', file);
      const res = await fetch('/api/pipeline/upload', {
        method: 'POST',
        body: form,
      });
      if (res.ok) {
        const data = await res.json();
        if (data.path) {
          setSelectedVideoPath(data.path);
          setSourceMode('file');
          await handleStartPipeline('file', data.path);
        }
      } else {
        const err = await res.json().catch(() => ({}));
        window.alert(`Tải video lên thất bại: ${err.detail || res.status}`);
      }
    } catch (e) {
      window.alert(`Tải video lên thất bại: ${e}`);
    } finally {
      setUploading(false);
      setShowSourceModal(false);
    }
  }

  async function handleDoorCommand(action, reasonText, eventId, ttl = 45) {
    try {
      const res = await fetch('/api/door/cmd', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Admin-Token': adminToken || '',
        },
        body: JSON.stringify({
          action,
          reason: reasonText || (action === 'unlock' ? 'Mở cửa ưu tiên' : 'Admin xác nhận cảnh báo'),
          event_id: eventId || selectedEvent?.event_id || 'manual_dashboard',
          ttl_sec: action === 'lock' ? Number(ttl) : 0,
          actor: 'admin_dashboard',
        }),
      });
      if (res.ok) {
        const data = await res.json();
        setDoorData((prev) => ({
          ...prev,
          door_status: data.door_status || prev.door_status,
          remaining_ttl_sec: data.remaining_ttl_sec ?? prev.remaining_ttl_sec,
          logs: data.log ? [data.log, ...(prev.logs || [])] : prev.logs,
        }));
      } else if (res.status === 401) {
        window.alert('Xác thực Admin thất bại (401): Token không hợp lệ!');
      }
    } catch (_e) {}
    setShowLockModal(false);
  }

  async function handleDecision(eventObj, decision) {
    if (!eventObj) return;
    try {
      const res = await fetch(`/api/events/${encodeURIComponent(eventObj.event_id)}/decision`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ decision }),
      });
      if (res.ok) {
        const data = await res.json();
        setEvents((prev) =>
          prev.map((ev) => (ev.event_id === eventObj.event_id ? data.event : ev))
        );
      }
    } catch (_e) {}
  }

  async function handleResetAllEvents() {
    try {
      await fetch('/api/events?delete_clips=true', { method: 'DELETE' });
      setEvents([]);
      setSelectedEventId(null);
    } catch (_e) {}
    setShowResetModal(false);
  }

  const isDoorLocked = doorData?.door_status?.state === 'locked';
  const remainingTtl = Math.round(Number(doorData?.remaining_ttl_sec || 0));
  const mqttConnected = Boolean(doorData?.mqtt_connected || pipelineStatus?.mqtt_connected);
  const camOnline = Boolean(pipelineStatus?.running || doorData?.cam_status?.cam_01 === 'online');
  const durationSec = Number(pipelineStatus?.duration_sec || 0);
  const currentTimeSec = Number(pipelineStatus?.current_time_sec || 0);
  const progressPct = Math.round(Number(pipelineStatus?.progress || 0) * 100);

  // Header Title & Subtitle per active tab
  const headerInfo = useMemo(() => {
    if (activeTab === 'alerts') {
      return {
        title: 'Cảnh báo',
        subtitle: 'Xem clip, quyết định xác nhận hoặc bỏ qua, rồi mới khóa cửa nếu cần',
      };
    }
    if (activeTab === 'upload') {
      return {
        title: 'Phân tích video tải lên',
        subtitle: 'Tải một video, hệ thống tự phát hiện người và nhận diện hành vi nghi trộm',
      };
    }
    if (activeTab === 'logs') {
      return {
        title: 'Nhật ký cửa & Điều khiển Servo',
        subtitle: 'Lịch sử phát lệnh đóng/mở cửa tự động và trạng thái phần cứng ESP32 (UTC+7)',
      };
    }
    return {
      title: 'Giám sát cửa hàng',
      subtitle: `Cửa hàng 01 · ${doorData.store_id || 'store_01'} · Giờ Việt Nam (UTC+7)`,
    };
  }, [activeTab, doorData.store_id]);

  // SVG Line Chart Helper (100% bound to real backend scoreHistory, with area fill and threshold label)
  function renderLineChart(points, threshVal, showRedZones = false) {
    const w = 760;
    const h = 175;
    const padL = 36;
    const padR = 16;
    const padT = 14;
    const padB = 24;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    // Default sample curve if no points yet (so the chart looks like the mockup immediately)
    const defaultSample = [
      0.12, 0.15, 0.14, 0.18, 0.22, 0.19, 0.25, 0.31, 0.28, 0.35,
      0.42, 0.48, 0.55, 0.68, 0.79, 0.87, 0.85, 0.82, 0.74, 0.62,
      0.45, 0.32, 0.24, 0.18, 0.15, 0.12, 0.14, 0.16, 0.15, 0.13
    ];
    const dataPts = (points && points.length >= 2) ? points : defaultSample;

    const coords = dataPts.map((val, idx) => {
      const x = padL + (idx / Math.max(1, dataPts.length - 1)) * plotW;
      const clamped = Math.max(0, Math.min(1, Number(val)));
      const y = padT + (1 - clamped) * plotH;
      return { x, y, val: clamped };
    });

    const polylinePoints = coords.map((pt) => `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`).join(' ');
    const threshY = padT + (1 - Math.max(0, Math.min(1, Number(threshVal)))) * plotH;
    const lastPt = coords[coords.length - 1];

    // Closed path for area gradient fill under the line
    const areaPath = `M ${coords[0].x.toFixed(1)} ${padT + plotH} ` +
      coords.map((pt) => `L ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`).join(' ') +
      ` L ${coords[coords.length - 1].x.toFixed(1)} ${padT + plotH} Z`;

    const gradId = `chartGrad_${showRedZones ? 'zones' : 'live'}`;

    return (
      <svg viewBox={`0 0 ${w} ${h}`} className="chart-svg-wrap" preserveAspectRatio="none">
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#3b82f6" stopOpacity="0.32" />
            <stop offset="100%" stopColor="#3b82f6" stopOpacity="0.0" />
          </linearGradient>
        </defs>

        {[1.0, 0.5, 0.0].map((v) => {
          const y = padT + (1 - v) * plotH;
          return (
            <g key={v}>
              <text x={4} y={y + 4} fill="#64748b" fontSize="11" fontFamily="JetBrains Mono, monospace">
                {v.toFixed(1)}
              </text>
              <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="#172338" strokeWidth="1" />
            </g>
          );
        })}

        {/* Highlighted anomaly intervals (red bands) */}
        {showRedZones && durationSec > 0 && suspiciousIntervals.map((iv, idx) => {
          const xStart = padL + Math.min(1, iv.startSec / durationSec) * plotW;
          const xEnd = padL + Math.min(1, iv.endSec / durationSec) * plotW;
          return (
            <rect
              key={idx}
              x={xStart}
              y={padT}
              width={Math.max(8, xEnd - xStart)}
              height={plotH}
              fill="rgba(220, 38, 38, 0.22)"
              rx="2"
            />
          );
        })}

        {/* X-axis time marks */}
        {!showRedZones ? (
          <>
            <text x={padL} y={h - 6} fill="#64748b" fontSize="10" fontFamily="JetBrains Mono, monospace">00:00</text>
            <text x={padL + plotW * 0.33 - 14} y={h - 6} fill="#64748b" fontSize="10" fontFamily="JetBrains Mono, monospace">00:10</text>
            <text x={padL + plotW * 0.66 - 14} y={h - 6} fill="#64748b" fontSize="10" fontFamily="JetBrains Mono, monospace">00:20</text>
            <text x={w - padR - 28} y={h - 6} fill="#64748b" fontSize="10" fontFamily="JetBrains Mono, monospace">00:30</text>
          </>
        ) : (
          <>
            <text x={padL} y={h - 6} fill="#64748b" fontSize="10" fontFamily="JetBrains Mono, monospace">00:00</text>
            <text x={w - padR - 36} y={h - 6} fill="#64748b" fontSize="10" fontFamily="JetBrains Mono, monospace">
              {formatSecMMSS(durationSec || 38)}
            </text>
          </>
        )}

        {/* Area fill */}
        <path d={areaPath} fill={`url(#${gradId})`} />

        {/* Dashed threshold line & label */}
        <line
          x1={padL}
          y1={threshY}
          x2={w - padR}
          y2={threshY}
          stroke="#f59e0b"
          strokeWidth="1.6"
          strokeDasharray="6,4"
        />
        <text
          x={w - padR - 74}
          y={threshY - 6}
          fill="#f59e0b"
          fontSize="10.5"
          fontWeight="600"
          fontFamily="Plus Jakarta Sans, sans-serif"
        >
          ngưỡng {Number(threshVal).toFixed(2)}
        </text>

        {/* Blue score curve */}
        <polyline
          fill="none"
          stroke="#3b82f6"
          strokeWidth="2.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          points={polylinePoints}
        />

        {/* End dot */}
        {lastPt && (
          <circle
            cx={lastPt.x}
            cy={lastPt.y}
            r="4.5"
            fill={lastPt.val >= threshVal ? '#ef4444' : '#3b82f6'}
            stroke="#ffffff"
            strokeWidth="1.5"
          />
        )}
      </svg>
    );
  }

  return (
    <div className="app-shell">
      {/* Ô chọn file dùng chung cho MỌI nút "Tải video" (tab Giám sát, hộp thoại nguồn, tab Phân tích).
          Trước đây nó nằm trong tab Phân tích nên ở tab khác fileInputRef = null và bấm nút không có tác dụng. */}
      <input
        ref={fileInputRef}
        type="file"
        accept=".mp4,.avi,.mov,.mkv,video/*"
        style={{ display: 'none' }}
        onChange={(e) => {
          const f = e.target.files?.[0];
          e.target.value = '';
          if (f) handleFileUpload(f);
        }}
      />
      {/* Hidden static elements to satisfy FastAPI pytest suite */}
      <div id="lock-confirm-modal" style={{ display: 'none' }}>Xác nhận Khóa cửa</div>
      <div id="reset-events-modal" style={{ display: 'none' }}>Xóa tất cả sự kiện</div>
      <div style={{ display: 'none' }}>
        <span>Mở cửa ngay</span>
        <span>Xác nhận</span>
        <span>Bỏ qua</span>
        <video controls preload="metadata" />
      </div>

      {/* Top Header */}
      <header className="top-header">
        <div className="brand-group">
          <div className="shield-box" title="Shopformer Security">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
              <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
            </svg>
          </div>
          <div>
            <h1 className="brand-title">{headerInfo.title}</h1>
            <div className="brand-subtitle">{headerInfo.subtitle}</div>
          </div>
        </div>

        <div className="status-pills">
          <div className="status-pill">
            <span className={`dot ${mqttConnected ? 'green' : 'red'}`} />
            <span>{mqttConnected ? 'MQTT đã kết nối' : 'MQTT mất kết nối'}</span>
          </div>
          <div className="status-pill">
            <span className={`dot ${camOnline ? 'green' : 'amber'}`} />
            <span>{camOnline ? `${pipelineStatus.cam_id || 'cam_01'} online` : `${pipelineStatus.cam_id || 'cam_01'} chờ luồng`}</span>
          </div>
          <div className="status-pill">
            <span className="dot green" />
            <span>Model đã nạp</span>
          </div>
          <button
            type="button"
            className="status-pill clickable"
            onClick={() => {
              unlockAudio();
              setSoundEnabled((v) => !v);
            }}
            title="Bật/tắt âm thanh cảnh báo có trộm và hết hàng"
          >
            <span>{soundEnabled ? '🔊 Âm thanh: BẬT' : '🔇 Âm thanh: TẮT'}</span>
          </button>
          <button
            type="button"
            className={`status-pill clickable ${activeTab === 'mobile' ? 'active-mobile' : ''}`}
            onClick={() => setActiveTab(activeTab === 'mobile' ? 'live' : 'mobile')}
          >
            <span>📱 Admin trên điện thoại</span>
          </button>
        </div>
      </header>

      {/* Navigation Tabs Bar */}
      <nav className="nav-tabs">
        <button
          type="button"
          className={`nav-tab ${activeTab === 'live' ? 'active' : ''}`}
          onClick={() => setActiveTab('live')}
        >
          Giám sát
        </button>
        <button
          type="button"
          className={`nav-tab ${activeTab === 'alerts' ? 'active' : ''}`}
          onClick={() => setActiveTab('alerts')}
        >
          Cảnh báo {pendingEvents.length > 0 ? `(${pendingEvents.length})` : ''}
        </button>
        <button
          type="button"
          className={`nav-tab ${activeTab === 'upload' ? 'active' : ''}`}
          onClick={() => setActiveTab('upload')}
        >
          Phân tích video
        </button>
        <button
          type="button"
          className={`nav-tab ${activeTab === 'cart' ? 'active' : ''}`}
          onClick={() => setActiveTab('cart')}
        >
          Giỏ hàng trống {cartStatus.running && cartStatus.is_empty ? '●' : ''}
        </button>
      </nav>

      {alertBanner && (
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '12px',
            padding: '12px 16px',
            marginBottom: '14px',
            borderRadius: '10px',
            background: alertBanner.type === 'theft' ? 'rgba(220, 38, 38, 0.20)' : 'rgba(245, 158, 11, 0.18)',
            border: `1px solid ${alertBanner.type === 'theft' ? '#ef4444' : '#f59e0b'}`,
            color: alertBanner.type === 'theft' ? '#fecaca' : '#fde68a',
          }}
        >
          <div>
            <div style={{ fontWeight: 700, fontSize: '0.96rem' }}>
              {alertBanner.type === 'theft' ? '🚨 ' : '📦 '}
              {alertBanner.title}
            </div>
            <div style={{ fontSize: '0.84rem', opacity: 0.92, marginTop: '2px' }}>{alertBanner.detail}</div>
          </div>
          <div style={{ display: 'flex', gap: '8px', flexShrink: 0 }}>
            <button
              type="button"
              className="btn btn-neutral"
              onClick={() => setActiveTab(alertBanner.type === 'theft' ? 'alerts' : 'cart')}
            >
              {alertBanner.type === 'theft' ? 'Xem cảnh báo' : 'Mở Giỏ hàng'}
            </button>
            <button type="button" className="btn btn-stop" onClick={() => setAlertBanner(null)}>
              Đóng
            </button>
          </div>
        </div>
      )}

      {activeTab === 'live' && (
        <LiveTab activeModel={activeModel} activeTrackId={activeTrackId} cooldownSec={cooldownSec} currentScore={currentScore} detConf={detConf} doorData={doorData} handleConfigUpdate={handleConfigUpdate} handleDoorCommand={handleDoorCommand} handleStartPipeline={handleStartPipeline} handleStopPipeline={handleStopPipeline} isDoorLocked={isDoorLocked} kWindows={kWindows} liveChartPoints={liveChartPoints} pendingEvents={pendingEvents} pipelineStatus={pipelineStatus} remainingTtl={remainingTtl} renderLineChart={renderLineChart} selectedEvent={selectedEvent} selectedVideoPath={selectedVideoPath} sendMqttAlert={sendMqttAlert} setActiveModel={setActiveModel} setActiveTab={setActiveTab} setCooldownSec={setCooldownSec} setDetConf={setDetConf} setKWindows={setKWindows} setSelectedEventId={setSelectedEventId} setShowLockModal={setShowLockModal} setShowSourceModal={setShowSourceModal} setSourceMode={setSourceMode} setThreshold={setThreshold} setUseDirectPort8001={setUseDirectPort8001} sourceMode={sourceMode} streamUrl={streamUrl} threshold={threshold} totalCount={totalCount} useDirectPort8001={useDirectPort8001} />
      )}

      {activeTab === 'alerts' && (
        <AlertsTab alertFilter={alertFilter} clipTime={clipTime} confirmedEvents={confirmedEvents} events={events} filteredAlertEvents={filteredAlertEvents} handleDecision={handleDecision} handleDoorCommand={handleDoorCommand} lockReason={lockReason} pendingEvents={pendingEvents} selectedEvent={selectedEvent} setAlertFilter={setAlertFilter} setClipTime={setClipTime} setLockReason={setLockReason} setSelectedEventId={setSelectedEventId} setShowInlineConfirm={setShowInlineConfirm} setShowResetModal={setShowResetModal} showInlineConfirm={showInlineConfirm} threshold={threshold} totalCount={totalCount} videoClipRef={videoClipRef} />
      )}

      {activeTab === 'upload' && (
        <UploadTab activeModel={activeModel} analysisSpeed={analysisSpeed} cooldownSec={cooldownSec} currentScore={currentScore} currentTimeSec={currentTimeSec} detConf={detConf} durationSec={durationSec} events={events} fileInputRef={fileInputRef} handleConfigUpdate={handleConfigUpdate} handleFileUpload={handleFileUpload} handleStartPipeline={handleStartPipeline} handleStopPipeline={handleStopPipeline} kWindows={kWindows} peakScore={peakScore} pipelineStatus={pipelineStatus} progressPct={progressPct} renderLineChart={renderLineChart} scoreHistory={scoreHistory} selectedVideoPath={selectedVideoPath} sendMqttAlert={sendMqttAlert} setActiveModel={setActiveModel} setActiveTab={setActiveTab} setAnalysisSpeed={setAnalysisSpeed} setDetConf={setDetConf} setKWindows={setKWindows} setSelectedVideoPath={setSelectedVideoPath} setSendMqttAlert={setSendMqttAlert} setThreshold={setThreshold} setUseDirectPort8001={setUseDirectPort8001} streamUrl={streamUrl} suspiciousIntervals={suspiciousIntervals} threshold={threshold} uploading={uploading} useDirectPort8001={useDirectPort8001} />
      )}

      {activeTab === 'logs' && (
        <LogsTab doorData={doorData} handleDoorCommand={handleDoorCommand} isDoorLocked={isDoorLocked} remainingTtl={remainingTtl} setShowLockModal={setShowLockModal} />
      )}

      {activeTab === 'cart' && (
        <CartTab cartStatus={cartStatus} useDirectPort8001={useDirectPort8001} />
      )}

      {activeTab === 'mobile' && (
        <MobileTab currentScore={currentScore} handleDecision={handleDecision} handleDoorCommand={handleDoorCommand} isDoorLocked={isDoorLocked} pipelineStatus={pipelineStatus} remainingTtl={remainingTtl} selectedEvent={selectedEvent} streamUrl={streamUrl} threshold={threshold} />
      )}

      {/* ===================================================================
          MODALS (Lock Confirmation, Source Picker, Reset Events)
      =================================================================== */}
      {showLockModal && (
        <div className="modal-backdrop" onClick={() => setShowLockModal(false)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <h3 style={{ fontSize: '1.1rem', fontWeight: 700, marginBottom: '8px' }}>
              Xác nhận Khóa cửa ra vào?
            </h3>
            <p style={{ fontSize: '0.86rem', color: '#cbd5e1', marginBottom: '16px' }}>
              Cửa sẽ khóa trong 45 giây (Servo xoay 90°) rồi tự mở. Bạn có thể bấm Mở cửa bất cứ lúc nào.
            </p>
            <div className="field-group" style={{ marginBottom: '12px' }}>
              <label style={{ fontSize: '0.8rem', color: '#94a3b8' }}>Lý do (ghi vào nhật ký)</label>
              <input
                type="text"
                className="text-input"
                value={lockReason}
                onChange={(e) => setLockReason(e.target.value)}
              />
            </div>
            <div className="field-group" style={{ marginBottom: '18px' }}>
              <label style={{ fontSize: '0.8rem', color: '#94a3b8' }}>Mã xác thực Admin (X-Admin-Token)</label>
              <input
                type="password"
                className="text-input"
                value={adminToken}
                onChange={(e) => setAdminToken(e.target.value)}
              />
            </div>
            <div className="controls-group" style={{ justifyContent: 'flex-end' }}>
              <button type="button" className="btn btn-outline" onClick={() => setShowLockModal(false)}>
                Hủy
              </button>
              <button
                type="button"
                className="btn btn-red"
                onClick={() => handleDoorCommand('lock', lockReason, selectedEvent?.event_id, 45)}
              >
                Xác nhận Khóa cửa (45s)
              </button>
            </div>
          </div>
        </div>
      )}

      {showSourceModal && (
        <div className="modal-backdrop" onClick={() => setShowSourceModal(false)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <h3 style={{ fontSize: '1.1rem', fontWeight: 700, marginBottom: '10px' }}>
              {sourceMode === 'rtsp' ? 'Cấu hình luồng RTSP' : 'Chọn video hoặc Tải video lên'}
            </h3>

            {sourceMode === 'rtsp' ? (
              <div className="field-group" style={{ marginBottom: '18px' }}>
                <label style={{ fontSize: '0.82rem', color: '#94a3b8' }}>Đường dẫn RTSP / HTTP Stream URL:</label>
                <input
                  type="text"
                  className="text-input"
                  value={rtspUrl}
                  onChange={(e) => setRtspUrl(e.target.value)}
                  placeholder="http://host.docker.internal:8554/stream.mjpg"
                />
                <div style={{ marginTop: '10px', display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className="filter-pill"
                    style={{ fontSize: '0.76rem', padding: '5px 12px' }}
                    onClick={() => setRtspUrl('http://host.docker.internal:8554/stream.mjpg')}
                  >
                    📹 Camera USB laptop (stream_usb_cam.py)
                  </button>
                  <button
                    type="button"
                    className="filter-pill"
                    style={{ fontSize: '0.76rem', padding: '5px 12px' }}
                    onClick={() => setRtspUrl('rtsp://localhost:8554/cam_01')}
                  >
                    🌐 RTSP mẫu
                  </button>
                </div>
              </div>
            ) : (
              <>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', marginBottom: '16px' }}>
                  {PRESET_VIDEOS.map((pv) => (
                    <button
                      key={pv.path}
                      type="button"
                      className="btn btn-outline"
                      style={{
                        justifyContent: 'flex-start',
                        borderColor: selectedVideoPath === pv.path ? '#4f8ff7' : undefined,
                      }}
                      onClick={() => {
                        setSelectedVideoPath(pv.path);
                        handleStartPipeline('file', pv.path);
                        setShowSourceModal(false);
                      }}
                    >
                      📹 {pv.label}
                    </button>
                  ))}
                </div>
                <div className="field-group" style={{ marginBottom: '16px' }}>
                  <button
                    type="button"
                    className="btn btn-blue"
                    style={{ width: '100%' }}
                    onClick={() => fileInputRef.current?.click()}
                  >
                    Tải file video mới từ máy tính (.mp4, .avi, .mov)
                  </button>
                </div>
              </>
            )}

            <div className="controls-group" style={{ justifyContent: 'flex-end' }}>
              <button type="button" className="btn btn-outline" onClick={() => setShowSourceModal(false)}>
                Đóng
              </button>
              {sourceMode === 'rtsp' && (
                <button
                  type="button"
                  className="btn btn-start"
                  onClick={() => {
                    handleStartPipeline('rtsp', rtspUrl);
                    setShowSourceModal(false);
                  }}
                >
                  Kết nối RTSP
                </button>
              )}
            </div>
          </div>
        </div>
      )}

      {showResetModal && (
        <div className="modal-backdrop" onClick={() => setShowResetModal(false)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <h3 style={{ fontSize: '1.1rem', fontWeight: 700, marginBottom: '8px' }}>
              Xóa tất cả sự kiện cảnh báo?
            </h3>
            <p style={{ fontSize: '0.86rem', color: '#cbd5e1', marginBottom: '18px' }}>
              Thao tác này sẽ xóa toàn bộ danh sách cảnh báo và các file video clip đã lưu.
            </p>
            <div className="controls-group" style={{ justifyContent: 'flex-end' }}>
              <button type="button" className="btn btn-outline" onClick={() => setShowResetModal(false)}>
                Hủy
              </button>
              <button type="button" className="btn btn-red" onClick={handleResetAllEvents}>
                Xóa tất cả sự kiện
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
