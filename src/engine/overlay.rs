//! Text overlay, subtitle parsing/rasterization, and font caching (CPU -> GPU overlay buffer).

use crate::code_card::MonospaceFontSet;
use crate::media;
use crate::subtitle::{self, SubtitleCue, SubtitleFormat};
use crate::timeline::{FilmSpec, SceneSpec, SubtitleTrackSpec, TextAlign, TextOverlay};
use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const MAX_FONT_CACHE_ENTRIES: usize = 16;
const MAX_SUBTITLE_CACHE_ENTRIES: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OverlaySig {
    Uninitialized,
    Empty,
    Hash(u64),
}

pub(super) struct OverlayState {
    default_font_bytes: Vec<u8>,
    font_cache: HashMap<PathBuf, ((u64, u128), Vec<u8>)>,
    font_cache_order: VecDeque<PathBuf>,
    cjk_fallback_fonts: Option<Arc<Vec<Vec<u8>>>>,
    code_font_cache: HashMap<Option<PathBuf>, ((u64, u128), MonospaceFontSet)>,
    code_font_order: VecDeque<Option<PathBuf>>,
    subtitle_cache: HashMap<u64, Vec<SubtitleCue>>,
    subtitle_cache_order: VecDeque<u64>,
    overlay_cpu: Vec<u8>,
    last_overlay_sig: OverlaySig,
}

impl OverlayState {
    pub(super) fn new(byte_len: u64) -> Result<Self, String> {
        let default_font_bytes = load_system_font()?;
        Ok(Self {
            default_font_bytes,
            font_cache: HashMap::new(),
            font_cache_order: VecDeque::new(),
            cjk_fallback_fonts: None,
            code_font_cache: HashMap::new(),
            code_font_order: VecDeque::new(),
            subtitle_cache: HashMap::new(),
            subtitle_cache_order: VecDeque::new(),
            overlay_cpu: vec![0u8; byte_len as usize],
            last_overlay_sig: OverlaySig::Uninitialized,
        })
    }

    pub(super) fn overlay_cpu(&self) -> &[u8] {
        &self.overlay_cpu
    }

    pub(super) fn is_empty(&self) -> bool {
        matches!(self.last_overlay_sig, OverlaySig::Empty)
    }

    pub(super) fn default_font_bytes(&self) -> &[u8] {
        &self.default_font_bytes
    }

    pub(super) fn cjk_fallback_fonts(&self) -> Option<Arc<Vec<Vec<u8>>>> {
        self.cjk_fallback_fonts.as_ref().map(Arc::clone)
    }

    pub(super) fn code_font_entry(
        &self,
        resolved_font: &Option<PathBuf>,
    ) -> Option<&((u64, u128), MonospaceFontSet)> {
        self.code_font_cache.get(resolved_font)
    }

    pub(super) fn ensure_font_cached(&mut self, path: &Path) -> Result<(), String> {
        let key = path.to_path_buf();
        let stamp = media::file_stamp(path);
        let hit = self
            .font_cache
            .get(&key)
            .map(|(s, _)| *s == stamp && stamp != (0, 0))
            .unwrap_or(false);
        if hit {
            if let Some(pos) = self.font_cache_order.iter().position(|k| k == &key) {
                let item = self.font_cache_order.remove(pos).expect("valid index");
                self.font_cache_order.push_back(item);
            }
            return Ok(());
        }
        let bytes = std::fs::read(path)
            .map_err(|e| format!("Failed to read font '{}': {e}", path.display()))?;
        FontRef::try_from_slice_and_index(&bytes, 0)
            .map_err(|e| format!("Invalid font file '{}': {e}", path.display()))?;
        if self.font_cache.remove(&key).is_some() {
            self.font_cache_order.retain(|k| k != &key);
        }
        while self.font_cache.len() >= MAX_FONT_CACHE_ENTRIES {
            if let Some(oldest) = self.font_cache_order.pop_front() {
                self.font_cache.remove(&oldest);
            } else {
                break;
            }
        }
        self.font_cache.insert(key.clone(), (stamp, bytes));
        self.font_cache_order.push_back(key);
        Ok(())
    }

    pub(super) fn ensure_code_font_cached(&mut self, resolved_font: &Option<PathBuf>) -> Result<(), String> {
        let stamp = resolved_font
            .as_deref()
            .map(media::file_stamp)
            .unwrap_or((1, 1));
        let hit = self
            .code_font_cache
            .get(resolved_font)
            .map(|(s, _)| *s == stamp && stamp != (0, 0))
            .unwrap_or(false);
        if hit {
            if let Some(pos) = self.code_font_order.iter().position(|k| k == resolved_font) {
                let item = self.code_font_order.remove(pos).expect("valid index");
                self.code_font_order.push_back(item);
            }
            return Ok(());
        }
        let loaded = MonospaceFontSet::load(resolved_font.as_deref())?;
        if self.code_font_cache.remove(resolved_font).is_some() {
            self.code_font_order.retain(|k| k != resolved_font);
        }
        while self.code_font_cache.len() >= MAX_FONT_CACHE_ENTRIES {
            if let Some(oldest) = self.code_font_order.pop_front() {
                self.code_font_cache.remove(&oldest);
            } else {
                break;
            }
        }
        self.code_font_cache
            .insert(resolved_font.clone(), (stamp, loaded));
        self.code_font_order.push_back(resolved_font.clone());
        Ok(())
    }

    pub(super) fn preload_scene_fonts(&mut self, spec: &FilmSpec, scene: &SceneSpec) -> Result<(), String> {
        if let Some(ref fp) = spec.font_path {
            let resolved = spec.resolve_path(fp);
            self.ensure_font_cached(&resolved)?;
        }
        for ov in &scene.overlays {
            if let Some(ref fp) = ov.font_path {
                let resolved = spec.resolve_path(fp);
                self.ensure_font_cached(&resolved)?;
            }
        }
        Ok(())
    }

    fn get_or_parse_subtitles(
        &mut self,
        spec: &FilmSpec,
        tracks: &[SubtitleTrackSpec],
    ) -> Result<Vec<(usize, Vec<SubtitleCue>)>, String> {
        let mut parsed = Vec::with_capacity(tracks.len());
        for (idx, tr) in tracks.iter().enumerate() {
            let resolved_file = if tr.content.is_none() {
                tr.path.as_deref().map(|rel| spec.resolve_path(rel))
            } else {
                None
            };
            let stamp = resolved_file.as_deref().map(media::file_stamp);

            let mut h = DefaultHasher::new();
            tr.path.hash(&mut h);
            tr.content.hash(&mut h);
            tr.format.hash(&mut h);
            spec.base_dir.hash(&mut h);
            stamp.hash(&mut h);
            let key = h.finish();

            if !self.subtitle_cache.contains_key(&key) {
                let fmt = tr.format.as_deref().and_then(|s| match s.to_ascii_lowercase().as_str() {
                    "srt" => Some(SubtitleFormat::Srt),
                    "vtt" | "webvtt" => Some(SubtitleFormat::Vtt),
                    "ass" | "ssa" => Some(SubtitleFormat::Ass),
                    _ => None,
                });

                let (content, hint): (String, Option<String>) = if let Some(ref c) = tr.content {
                    (c.clone(), tr.path.clone())
                } else if let Some(ref resolved) = resolved_file {
                    let raw = std::fs::read_to_string(resolved).map_err(|e| {
                        format!("Failed to read subtitle file '{}': {e}", resolved.display())
                    })?;
                    (raw, Some(resolved.to_string_lossy().into_owned()))
                } else {
                    (String::new(), None)
                };

                let cues = if content.trim().is_empty() {
                    Vec::new()
                } else {
                    subtitle::parse_subtitles(&content, fmt, hint.as_deref())?
                };
                while self.subtitle_cache.len() >= MAX_SUBTITLE_CACHE_ENTRIES {
                    if let Some(oldest) = self.subtitle_cache_order.pop_front() {
                        self.subtitle_cache.remove(&oldest);
                    } else {
                        break;
                    }
                }
                self.subtitle_cache.insert(key, cues);
                self.subtitle_cache_order.push_back(key);
            } else if let Some(pos) = self.subtitle_cache_order.iter().position(|&k| k == key) {
                let item = self.subtitle_cache_order.remove(pos).expect("valid index");
                self.subtitle_cache_order.push_back(item);
            }

            let cues = self.subtitle_cache.get(&key).cloned().unwrap_or_default();
            parsed.push((idx, cues));
        }
        Ok(parsed)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn update_if_needed(
        &mut self,
        queue: &wgpu::Queue,
        overlay_buf: &wgpu::Buffer,
        width: u32,
        height: u32,
        spec: &FilmSpec,
        overlays: &[TextOverlay],
        local_t: f32,
        scene_duration: f32,
        global_t: f32,
        scene_subtitles: &[SubtitleTrackSpec],
    ) -> Result<(), String> {
        self.preload_scene_fonts(
            spec,
            &SceneSpec {
                overlays: overlays.to_vec(),
                ..Default::default()
            },
        )?;

        let film_subs = self.get_or_parse_subtitles(spec, &spec.subtitles)?;
        let scene_subs = self.get_or_parse_subtitles(spec, scene_subtitles)?;

        let mut h = DefaultHasher::new();
        scene_duration.to_bits().hash(&mut h);
        spec.font_path.hash(&mut h);
        if let Some(ref fp) = spec.font_path {
            let p = spec.resolve_path(fp);
            self.font_cache.get(&p).map(|(s, _)| *s).hash(&mut h);
        }

        let mut active_overlays: Vec<(&TextOverlay, f32)> = Vec::new();
        for ov in overlays {
            let ov_end = ov.effective_end(scene_duration);
            if local_t >= ov.start && local_t <= ov_end {
                let a_in = ((local_t - ov.start) / ov.fade.max(0.01)).min(1.0);
                let a_out = ((ov_end - local_t) / ov.fade.max(0.01)).min(1.0);
                let a = (a_in.min(a_out) * 25.0).round() / 25.0;
                if a > 0.01 {
                    ov.text.hash(&mut h);
                    ((a * 100.0) as u32).hash(&mut h);
                    ov.x.to_bits().hash(&mut h);
                    ov.y.to_bits().hash(&mut h);
                    ov.size.to_bits().hash(&mut h);
                    ov.color.hash(&mut h);
                    ov.tracking.to_bits().hash(&mut h);
                    ov.align.hash(&mut h);
                    ov.max_width.map(f32::to_bits).hash(&mut h);
                    ov.line_height.map(f32::to_bits).hash(&mut h);
                    ov.font_path.hash(&mut h);
                    if let Some(ref fp) = ov.font_path {
                        let p = spec.resolve_path(fp);
                        self.font_cache.get(&p).map(|(s, _)| *s).hash(&mut h);
                    }
                    ov.start.to_bits().hash(&mut h);
                    ov.end.map(f32::to_bits).hash(&mut h);
                    ov.fade.to_bits().hash(&mut h);
                    active_overlays.push((ov, a));
                }
            }
        }
        active_overlays.len().hash(&mut h);

        struct ActiveCueRender<'a> {
            track: &'a SubtitleTrackSpec,
            cue: SubtitleCue,
            time: f32,
        }
        let mut active_cues: Vec<ActiveCueRender<'_>> = Vec::new();

        for (t_idx, cues) in &film_subs {
            let track = &spec.subtitles[*t_idx];
            for cue in subtitle::active_cues(cues, global_t) {
                hash_subtitle_cue(&mut h, track, cue, global_t);
                active_cues.push(ActiveCueRender {
                    track,
                    cue: cue.clone(),
                    time: global_t,
                });
            }
        }
        for (t_idx, cues) in &scene_subs {
            let track = &scene_subtitles[*t_idx];
            for cue in subtitle::active_cues(cues, local_t) {
                hash_subtitle_cue(&mut h, track, cue, local_t);
                active_cues.push(ActiveCueRender {
                    track,
                    cue: cue.clone(),
                    time: local_t,
                });
            }
        }
        active_cues.len().hash(&mut h);

        let sig = if active_overlays.is_empty() && active_cues.is_empty() {
            OverlaySig::Empty
        } else {
            OverlaySig::Hash(h.finish())
        };

        if sig == self.last_overlay_sig {
            return Ok(());
        }
        self.last_overlay_sig = sig;
        self.overlay_cpu.fill(0);

        if matches!(sig, OverlaySig::Empty) {
            queue.write_buffer(overlay_buf, 0, &self.overlay_cpu);
            return Ok(());
        }

        let needs_cjk = active_overlays
            .iter()
            .any(|(ov, _)| !ov.text.is_ascii())
            || active_cues
                .iter()
                .any(|ac| !ac.cue.text.is_ascii());
        if needs_cjk && self.cjk_fallback_fonts.is_none() {
            self.cjk_fallback_fonts = Some(Arc::new(load_cjk_fallback_fonts()));
        }

        let default_font = FontRef::try_from_slice_and_index(&self.default_font_bytes, 0)
            .map_err(|e| format!("Default font parse failed: {e}"))?;
        let fallback_refs: Vec<FontRef<'_>> = self
            .cjk_fallback_fonts
            .as_deref()
            .map(|fonts| {
                fonts
                    .iter()
                    .filter_map(|b| FontRef::try_from_slice_and_index(b, 0).ok())
                    .collect()
            })
            .unwrap_or_default();

        let film_font_ref: Option<FontRef<'_>> = match spec.font_path {
            Some(ref fp) => {
                let p = spec.resolve_path(fp);
                let bytes = &self
                    .font_cache
                    .get(&p)
                    .ok_or_else(|| format!("Font '{}' missing from font cache", p.display()))?
                    .1;
                Some(FontRef::try_from_slice_and_index(bytes, 0).map_err(|e| {
                    format!("Invalid cached font '{}': {e}", p.display())
                })?)
            }
            None => None,
        };

        for (ov, alpha) in active_overlays {
            let ov_font_ref: Option<FontRef<'_>> = match ov.font_path {
                Some(ref fp) => {
                    let p = spec.resolve_path(fp);
                    let bytes = &self
                        .font_cache
                        .get(&p)
                        .ok_or_else(|| format!("Font '{}' missing from font cache", p.display()))?
                        .1;
                    Some(FontRef::try_from_slice_and_index(bytes, 0).map_err(|e| {
                        format!("Invalid cached font '{}': {e}", p.display())
                    })?)
                }
                None => None,
            };
            let primary = ov_font_ref
                .as_ref()
                .or(film_font_ref.as_ref())
                .unwrap_or(&default_font);

            rasterize_text(
                &mut self.overlay_cpu,
                width,
                height,
                primary,
                &fallback_refs,
                ov,
                alpha,
            );
        }

        let sub_primary = film_font_ref.as_ref().unwrap_or(&default_font);
        let mut y_slots: HashMap<i32, usize> = HashMap::new();
        for item in active_cues {
            let bucket = (item.track.y * 100.0).round() as i32;
            let slot = *y_slots.get(&bucket).unwrap_or(&0);
            y_slots.insert(bucket, slot + 1);
            let stack_dy = if slot == 0 {
                0.0
            } else {
                (slot as f32) * (item.track.font_size.max(8.0) * 1.65) / (height.max(1) as f32)
            };
            let eff_y = (item.track.y - stack_dy).clamp(0.05, 0.98);
            rasterize_subtitle_cue(
                &mut self.overlay_cpu,
                width,
                height,
                sub_primary,
                &fallback_refs,
                item.track,
                &item.cue,
                item.time,
                eff_y,
            );
        }

        queue.write_buffer(overlay_buf, 0, &self.overlay_cpu);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Font Loading & Text / Subtitle Rasterizer
// ---------------------------------------------------------------------------

pub(super) fn load_system_font() -> Result<Vec<u8>, String> {
    let candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ];
    for p in candidates {
        if let Ok(bytes) = std::fs::read(p) {
            if FontRef::try_from_slice_and_index(&bytes, 0).is_ok() {
                return Ok(bytes);
            }
        }
    }
    Err("No system TTF font found for text overlays".into())
}

fn load_cjk_fallback_fonts() -> Vec<Vec<u8>> {
    let candidates = [
        // Windows
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\mingliu.ttc",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\meiryo.ttc",
        r"C:\Windows\Fonts\malgun.ttf",
        // macOS
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        // Linux
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ];
    let mut out = Vec::new();
    for p in candidates {
        if let Ok(bytes) = std::fs::read(p) {
            if FontRef::try_from_slice_and_index(&bytes, 0).is_ok() {
                out.push(bytes);
            }
        }
    }
    out
}

fn is_cjk_breakable(ch: char) -> bool {
    let cp = ch as u32;
    (0x3000..=0x30FF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x4E00..=0x9FFF).contains(&cp)
        || (0xAC00..=0xD7AF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0xFF00..=0xFFEF).contains(&cp)
}

fn pick_font<'a>(
    ch: char,
    primary: &'a FontRef<'a>,
    fallbacks: &'a [FontRef<'a>],
) -> &'a FontRef<'a> {
    if primary.glyph_id(ch).0 != 0 {
        return primary;
    }
    for fb in fallbacks {
        if fb.glyph_id(ch).0 != 0 {
            return fb;
        }
    }
    primary
}

fn measure_line_width(
    text: &str,
    primary: &FontRef<'_>,
    fallbacks: &[FontRef<'_>],
    scale: PxScale,
    tracking: f32,
) -> f32 {
    if text.is_empty() {
        return 0.0;
    }
    let mut total = 0.0f32;
    let mut count = 0usize;
    for ch in text.chars() {
        let font = pick_font(ch, primary, fallbacks);
        let gid = font.glyph_id(ch);
        total += font.as_scaled(scale).h_advance(gid) + tracking;
        count += 1;
    }
    if count > 0 {
        (total - tracking).max(0.0)
    } else {
        0.0
    }
}

/// Wrap text into visual lines splitting on `\n` and wrapping greedily within `max_width_px`.
pub fn wrap_text_lines(
    text: &str,
    primary: &FontRef<'_>,
    fallbacks: &[FontRef<'_>],
    scale: PxScale,
    tracking: f32,
    max_width_px: Option<f32>,
) -> Vec<String> {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut out = Vec::new();

    for paragraph in normalized.split('\n') {
        let Some(limit) = max_width_px.filter(|&w| w > 0.0) else {
            out.push(paragraph.to_string());
            continue;
        };

        if paragraph.is_empty() {
            out.push(String::new());
            continue;
        }

        let para_start_len = out.len();
        let tokens = tokenize_wrap_units(paragraph);
        let mut current = String::new();

        for tok in tokens {
            let is_space = tok.chars().all(|c| c.is_whitespace());
            if current.is_empty() && is_space {
                continue;
            }

            let candidate = if current.is_empty() {
                tok.clone()
            } else {
                format!("{current}{tok}")
            };
            let cand_w = measure_line_width(&candidate, primary, fallbacks, scale, tracking);

            if cand_w <= limit {
                current = candidate;
                continue;
            }

            if !current.is_empty() {
                let trimmed = current.trim_end().to_string();
                out.push(trimmed);
                current.clear();
                if is_space {
                    continue;
                }
            }

            // Single token still exceeds limit -> fall back to char-level breaking
            if measure_line_width(&tok, primary, fallbacks, scale, tracking) <= limit {
                current = tok;
            } else {
                for ch in tok.chars() {
                    let mut next = current.clone();
                    next.push(ch);
                    if !current.is_empty()
                        && measure_line_width(&next, primary, fallbacks, scale, tracking) > limit
                    {
                        out.push(current.trim_end().to_string());
                        current.clear();
                    }
                    current.push(ch);
                }
            }
        }

        if !current.is_empty() || out.len() == para_start_len {
            out.push(current.trim_end().to_string());
        }
    }

    if out.is_empty() {
        out.push(String::new());
    }
    out
}

fn tokenize_wrap_units(paragraph: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut buf = String::new();
    let mut buf_ws: Option<bool> = None;

    for ch in paragraph.chars() {
        if is_cjk_breakable(ch) {
            if !buf.is_empty() {
                tokens.push(std::mem::take(&mut buf));
                buf_ws = None;
            }
            tokens.push(ch.to_string());
            continue;
        }

        let ws = ch.is_whitespace();
        match buf_ws {
            Some(prev) if prev == ws => buf.push(ch),
            Some(_) => {
                tokens.push(std::mem::take(&mut buf));
                buf.push(ch);
                buf_ws = Some(ws);
            }
            None => {
                buf.push(ch);
                buf_ws = Some(ws);
            }
        }
    }
    if !buf.is_empty() {
        tokens.push(buf);
    }
    tokens
}

#[inline]
pub(super) fn blend_porter_duff_over(buf: &mut [u8], idx: usize, rgb: [u8; 3], cov: f32, alpha: f32) {
    let src_a = (cov * alpha).clamp(0.0, 1.0);
    if src_a <= 0.0 {
        return;
    }
    let dst_a = buf[idx + 3] as f32 / 255.0;
    let out_a = src_a + dst_a * (1.0 - src_a);
    if out_a > 0.0 {
        let sr = rgb[0] as f32 / 255.0;
        let sg = rgb[1] as f32 / 255.0;
        let sb = rgb[2] as f32 / 255.0;
        let dr = buf[idx] as f32 / 255.0;
        let dg = buf[idx + 1] as f32 / 255.0;
        let db = buf[idx + 2] as f32 / 255.0;
        let inv_sa = 1.0 - src_a;
        let out_r = (sr * src_a + dr * dst_a * inv_sa) / out_a;
        let out_g = (sg * src_a + dg * dst_a * inv_sa) / out_a;
        let out_b = (sb * src_a + db * dst_a * inv_sa) / out_a;
        buf[idx] = (out_r * 255.0).round().clamp(0.0, 255.0) as u8;
        buf[idx + 1] = (out_g * 255.0).round().clamp(0.0, 255.0) as u8;
        buf[idx + 2] = (out_b * 255.0).round().clamp(0.0, 255.0) as u8;
        buf[idx + 3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
    }
}

pub(super) fn rasterize_text(
    buf: &mut [u8],
    width: u32,
    height: u32,
    primary: &FontRef<'_>,
    fallbacks: &[FontRef<'_>],
    ov: &TextOverlay,
    alpha: f32,
) {
    let scale = PxScale::from(ov.size.max(1.0));
    let scaled_primary = primary.as_scaled(scale);
    let line_height = ov.line_height.unwrap_or(1.25).max(0.5);
    let max_width_px = ov
        .max_width
        .map(|w| if w <= 1.0 { w * width as f32 } else { w });
    let lines = wrap_text_lines(&ov.text, primary, fallbacks, scale, ov.tracking, max_width_px);

    let line_step = ov.size * line_height;
    let total_h = (lines.len().saturating_sub(1) as f32) * line_step;
    let first_baseline_y =
        ov.y * height as f32 - total_h * 0.5 + scaled_primary.ascent() * 0.35;
    let anchor_x = ov.x * width as f32;

    for (line_idx, line) in lines.iter().enumerate() {
        let line_w = measure_line_width(line, primary, fallbacks, scale, ov.tracking);
        let mut cursor_x = match ov.align {
            TextAlign::Center => anchor_x - line_w * 0.5,
            TextAlign::Left => anchor_x,
            TextAlign::Right => anchor_x - line_w,
        };
        let baseline_y = first_baseline_y + (line_idx as f32) * line_step;

        for ch in line.chars() {
            let font = pick_font(ch, primary, fallbacks);
            let gid = font.glyph_id(ch);
            let glyph = gid.with_scale_and_position(scale, ab_glyph::point(cursor_x, baseline_y));
            if let Some(outlined) = font.outline_glyph(glyph) {
                let bounds = outlined.px_bounds();
                outlined.draw(|gx, gy, cov| {
                    let px = bounds.min.x as i32 + gx as i32;
                    let py = bounds.min.y as i32 + gy as i32;
                    if px >= 0 && px < width as i32 && py >= 0 && py < height as i32 {
                        let idx = ((py as u32 * width + px as u32) * 4) as usize;
                        blend_porter_duff_over(buf, idx, ov.color, cov, alpha);
                    }
                });
            }
            cursor_x += font.as_scaled(scale).h_advance(gid) + ov.tracking;
        }
    }
}

fn hash_subtitle_cue(
    h: &mut impl Hasher,
    track: &SubtitleTrackSpec,
    cue: &SubtitleCue,
    t: f32,
) {
    track.y.to_bits().hash(h);
    track.font_size.to_bits().hash(h);
    track.max_width.map(f32::to_bits).hash(h);
    track.color.hash(h);
    track.highlight_color.hash(h);
    track.bg_color.hash(h);
    track.word_highlight.hash(h);
    cue.text.hash(h);
    cue.start.to_bits().hash(h);
    cue.end.to_bits().hash(h);
    if track.word_highlight {
        let words = subtitle::compute_word_highlights(cue, t);
        for w in words {
            w.text.hash(h);
            w.active.hash(h);
            w.spoken.hash(h);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_subtitle_cue(
    buf: &mut [u8],
    width: u32,
    height: u32,
    primary: &FontRef<'_>,
    fallbacks: &[FontRef<'_>],
    track: &SubtitleTrackSpec,
    cue: &SubtitleCue,
    t: f32,
    eff_y: f32,
) {
    let scale = PxScale::from(track.font_size.max(8.0));
    let max_width_px = track
        .max_width
        .map(|w| if w <= 1.0 { w * width as f32 } else { w });

    if !track.word_highlight {
        let lines = wrap_text_lines(&cue.text, primary, fallbacks, scale, 0.0, max_width_px);
        if let Some(bg) = track.bg_color {
            draw_subtitle_bg_box(buf, width, height, primary, fallbacks, scale, &lines, eff_y, bg);
        }
        let ov = TextOverlay {
            text: cue.text.clone(),
            x: 0.5,
            y: eff_y,
            size: track.font_size,
            color: track.color,
            align: TextAlign::Center,
            max_width: track.max_width,
            ..Default::default()
        };
        rasterize_text(buf, width, height, primary, fallbacks, &ov, 1.0);
        return;
    }

    let word_states = subtitle::compute_word_highlights(cue, t);
    if word_states.is_empty() {
        return;
    }

    let space_w = {
        let f = pick_font(' ', primary, fallbacks);
        f.as_scaled(scale).h_advance(f.glyph_id(' '))
    };
    let limit = max_width_px.unwrap_or(width as f32 * 0.9);

    // Group words into wrapped lines preserving exact inter-token spacing (syllables & CJK).
    let mut lines: Vec<Vec<(String, bool, bool)>> = Vec::new();
    let mut cur_line: Vec<(String, bool, bool)> = Vec::new();
    let mut cur_w = 0.0f32;

    for w in &word_states {
        let w_px = measure_line_width(&w.text, primary, fallbacks, scale, 0.0);
        let gap = if cur_line.is_empty() || !w.space_before {
            0.0
        } else {
            space_w
        };
        if !cur_line.is_empty() && cur_w + gap + w_px > limit {
            lines.push(std::mem::take(&mut cur_line));
            cur_w = 0.0;
        }
        let need_space = !cur_line.is_empty() && w.space_before;
        cur_w += if need_space { space_w } else { 0.0 } + w_px;
        cur_line.push((w.text.clone(), w.active || w.spoken, need_space));
    }
    if !cur_line.is_empty() {
        lines.push(cur_line);
    }

    let plain_lines: Vec<String> = lines
        .iter()
        .map(|l| {
            let mut s = String::new();
            for (txt, _, sp) in l {
                if *sp {
                    s.push(' ');
                }
                s.push_str(txt);
            }
            s
        })
        .collect();

    if let Some(bg) = track.bg_color {
        draw_subtitle_bg_box(
            buf,
            width,
            height,
            primary,
            fallbacks,
            scale,
            &plain_lines,
            eff_y,
            bg,
        );
    }

    let scaled_primary = primary.as_scaled(scale);
    let line_step = track.font_size * 1.25;
    let total_h = (lines.len().saturating_sub(1) as f32) * line_step;
    let first_baseline = eff_y * height as f32 - total_h * 0.5 + scaled_primary.ascent() * 0.35;

    for (line_idx, words) in lines.iter().enumerate() {
        let line_str = &plain_lines[line_idx];
        let line_w = measure_line_width(line_str, primary, fallbacks, scale, 0.0);
        let mut cursor_x = (width as f32) * 0.5 - line_w * 0.5;
        let baseline_y = first_baseline + (line_idx as f32) * line_step;

        for (word_txt, highlighted, need_space) in words {
            if *need_space {
                cursor_x += space_w;
            }
            let color = if *highlighted {
                track.highlight_color
            } else {
                track.color
            };
            for ch in word_txt.chars() {
                let font = pick_font(ch, primary, fallbacks);
                let gid = font.glyph_id(ch);
                let glyph = gid.with_scale_and_position(scale, ab_glyph::point(cursor_x, baseline_y));
                if let Some(outlined) = font.outline_glyph(glyph) {
                    let bounds = outlined.px_bounds();
                    outlined.draw(|gx, gy, cov| {
                        let px = bounds.min.x as i32 + gx as i32;
                        let py = bounds.min.y as i32 + gy as i32;
                        if px >= 0 && px < width as i32 && py >= 0 && py < height as i32 {
                            let idx = ((py as u32 * width + px as u32) * 4) as usize;
                            blend_porter_duff_over(buf, idx, color, cov, 1.0);
                        }
                    });
                }
                cursor_x += font.as_scaled(scale).h_advance(gid);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_subtitle_bg_box(
    buf: &mut [u8],
    width: u32,
    height: u32,
    primary: &FontRef<'_>,
    fallbacks: &[FontRef<'_>],
    scale: PxScale,
    lines: &[String],
    norm_y: f32,
    bg_rgba: [u8; 4],
) {
    if bg_rgba[3] == 0 || lines.is_empty() {
        return;
    }
    let max_w = lines
        .iter()
        .map(|l| measure_line_width(l, primary, fallbacks, scale, 0.0))
        .fold(0.0f32, f32::max);
    let line_step = scale.y * 1.25;
    let total_h = (lines.len() as f32) * line_step;
    let pad_x = 18.0;
    let pad_y = 10.0;
    let cx = width as f32 * 0.5;
    let cy = norm_y * height as f32;

    let x0 = ((cx - max_w * 0.5 - pad_x).floor() as i32).max(0) as u32;
    let x1 = ((cx + max_w * 0.5 + pad_x).ceil() as i32).min(width as i32) as u32;
    let y0 = ((cy - total_h * 0.5 - pad_y).floor() as i32).max(0) as u32;
    let y1 = ((cy + total_h * 0.5 + pad_y).ceil() as i32).min(height as i32) as u32;
    let bg_a = bg_rgba[3] as f32 / 255.0;

    for y in y0..y1 {
        for x in x0..x1 {
            let idx = ((y * width + x) * 4) as usize;
            blend_porter_duff_over(buf, idx, [bg_rgba[0], bg_rgba[1], bg_rgba[2]], 1.0, bg_a);
        }
    }
}

