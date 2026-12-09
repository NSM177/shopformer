// Web Audio API + SpeechSynthesis helper (khong can file mp3 ngoai)
let sharedCtx = null;

function getAudioCtx() {
  if (typeof window === 'undefined') return null;
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) return null;
  if (!sharedCtx) {
    sharedCtx = new Ctx();
  }
  if (sharedCtx.state === 'suspended') {
    sharedCtx.resume().catch(() => {});
  }
  return sharedCtx;
}

export function unlockAudio() {
  getAudioCtx();
}

function playTone(ctx, freq, startOffset, duration, type = 'sine', peakGain = 0.22) {
  const now = ctx.currentTime + startOffset;
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = type;
  osc.frequency.setValueAtTime(freq, now);
  gain.gain.setValueAtTime(0.001, now);
  gain.gain.exponentialRampToValueAtTime(peakGain, now + 0.02);
  gain.gain.exponentialRampToValueAtTime(0.001, now + duration);
  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.start(now);
  osc.stop(now + duration + 0.02);
}

function speakVi(text) {
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = 'vi-VN';
    utter.rate = 1.05;
    utter.volume = 1.0;
    window.speechSynthesis.speak(utter);
  } catch (_e) {
    // Bo qua neu trinh duyet khong ho tro TTS
  }
}

export function playTheftAlertSound() {
  const ctx = getAudioCtx();
  if (ctx) {
    // 3 hoi coi khan cap cao-thap-cao
    playTone(ctx, 920, 0.0, 0.22, 'sawtooth', 0.18);
    playTone(ctx, 680, 0.25, 0.22, 'sawtooth', 0.18);
    playTone(ctx, 960, 0.50, 0.28, 'sawtooth', 0.20);
  }
  speakVi('Cảnh báo, phát hiện có trộm!');
}

export function playEmptyCartSound() {
  const ctx = getAudioCtx();
  if (ctx) {
    // 2 tieng chuong nhe bao nhan vien bo sung hang
    playTone(ctx, 587, 0.0, 0.18, 'sine', 0.22);
    playTone(ctx, 784, 0.20, 0.28, 'sine', 0.22);
  }
  speakVi('Thông báo nhân viên, giỏ hàng đã hết hàng, cần bổ sung!');
}
