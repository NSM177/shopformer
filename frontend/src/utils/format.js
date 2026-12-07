export const PRESET_VIDEOS = [
  { path: 'data/theft_overhead_cctv.mp4', label: 'Camera CCTV góc cao: Ăn trộm quầy hàng (theft_overhead_cctv.mp4)' },
  { path: 'data/supermarket_theft.mp4', label: 'Siêu thị: Hành vi nghi trộm kệ hàng (supermarket_theft.mp4)' },
  { path: 'data/cctv_high_angle.mp4', label: 'Camera góc cao: Người đi lại bình thường (cctv_high_angle.mp4)' },
  { path: 'data/demo.mp4', label: 'Clip mua sắm bình thường (demo.mp4)' },
];

export function formatTimeOnly(isoStr) {
  if (!isoStr) return '—';
  const match = String(isoStr).match(/(\d{2}:\d{2}:\d{2})/);
  return match ? match[1] : String(isoStr);
}

export function formatDateTimeVN(isoStr) {
  if (!isoStr) return '—';
  const s = String(isoStr).replace('T', ' ');
  return s.replace(/\+07:00$/, '').slice(0, 19);
}

export function formatSecMMSS(sec) {
  const s = Math.max(0, Math.floor(Number(sec || 0)));
  const mm = String(Math.floor(s / 60)).padStart(2, '0');
  const ss = String(s % 60).padStart(2, '0');
  return `${mm}:${ss}`;
}

export function shortEventId(eid) {
  if (!eid) return '—';
  const s = String(eid);
  if (s.length <= 16) return s;
  return `${s.slice(0, 8)}...${s.slice(-4)}`;
}

export function clipFileName(clipPath) {
  if (!clipPath) return '';
  return String(clipPath).replace(/\\/g, '/').split('/').pop() || '';
}
