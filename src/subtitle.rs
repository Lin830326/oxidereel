use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubtitleFormat {
    Srt,
    Vtt,
    Ass,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SubtitleWord {
    pub text: String,
    pub start: f32,
    pub end: f32,
    pub space_before: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SubtitleCue {
    pub start: f32,
    pub end: f32,
    pub text: String,
    pub words: Vec<SubtitleWord>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WordHighlight {
    pub text: String,
    pub start: f32,
    pub end: f32,
    pub active: bool,
    pub spoken: bool,
    pub progress: f32,
    pub space_before: bool,
}

pub fn detect_format(content: &str, path_hint: Option<&str>) -> SubtitleFormat {
    if let Some(p) = path_hint {
        if let Some(ext) = Path::new(p).extension().and_then(|e| e.to_str()) {
            match ext.to_ascii_lowercase().as_str() {
                "vtt" => return SubtitleFormat::Vtt,
                "ass" | "ssa" => return SubtitleFormat::Ass,
                "srt" => return SubtitleFormat::Srt,
                _ => {}
            }
        }
    }

    let trimmed = content.trim_start_matches('\u{FEFF}').trim_start();
    if trimmed.starts_with("WEBVTT") {
        SubtitleFormat::Vtt
    } else if trimmed.contains("[Script Info]")
        || trimmed.contains("[Events]")
        || trimmed.lines().any(|l| l.trim_start().starts_with("Dialogue:"))
    {
        SubtitleFormat::Ass
    } else {
        SubtitleFormat::Srt
    }
}

pub fn parse_subtitles(
    content: &str,
    format: Option<SubtitleFormat>,
    path_hint: Option<&str>,
) -> Result<Vec<SubtitleCue>, String> {
    let fmt = format.unwrap_or_else(|| detect_format(content, path_hint));
    match fmt {
        SubtitleFormat::Srt => parse_srt(content),
        SubtitleFormat::Vtt => parse_vtt(content),
        SubtitleFormat::Ass => parse_ass(content),
    }
}

fn normalize_lines(content: &str) -> Vec<String> {
    content
        .trim_start_matches('\u{FEFF}')
        .replace("\r\n", "\n")
        .replace('\r', "\n")
        .lines()
        .map(|l| l.to_string())
        .collect()
}

fn is_subtitle_markup_tag(inner: &str) -> bool {
    if inner.is_empty() {
        return false;
    }
    let first = inner.as_bytes()[0];
    // Reject math expressions like `x < 10 and y > 5` (whitespace after `<`).
    if first.is_ascii_whitespace() {
        return false;
    }
    // WebVTT inline cue timestamp `<00:01.200>`
    if first.is_ascii_digit() {
        return inner.contains(':')
            && inner
                .bytes()
                .all(|b| b.is_ascii_digit() || b == b':' || b == b'.');
    }
    // HTML / WebVTT tag `<b...>, </i>, <c.cyan>, <v Speaker>, <font color="...">, <ruby>, <rt>`
    let name_part = inner.strip_prefix('/').unwrap_or(inner);
    let tag_name: &str = name_part
        .split(|c: char| c.is_ascii_whitespace() || c == '.' || c == '=')
        .next()
        .unwrap_or("");
    matches!(
        tag_name.to_ascii_lowercase().as_str(),
        "b" | "i" | "u" | "s" | "c" | "v" | "lang" | "ruby" | "rt" | "font" | "span" | "br"
    )
}

fn strip_angle_tags(input: &str) -> String {
    if !input.contains('<') {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    let bytes = input.as_bytes();
    while i < bytes.len() {
        if bytes[i] == b'<' {
            if let Some(rel_end) = input[i + 1..].find('>') {
                let inner = &input[i + 1..i + 1 + rel_end];
                if is_subtitle_markup_tag(inner) {
                    i += rel_end + 2;
                    continue;
                }
            }
        }
        let ch = input[i..].chars().next().expect("non-empty");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Parse `HH:MM:SS,mmm`, `HH:MM:SS.mmm`, or `MM:SS.mmm` timestamps into seconds.
fn parse_srt_vtt_timestamp(raw: &str) -> Result<f32, String> {
    let token = raw.split_whitespace().next().unwrap_or("").trim();
    let normalized = token.replace(',', ".");
    let parts: Vec<&str> = normalized.split(':').collect();
    match parts.len() {
        2 => {
            let mins: f32 = parts[0]
                .parse()
                .map_err(|_| format!("Invalid timestamp minutes: '{raw}'"))?;
            let secs: f32 = parts[1]
                .parse()
                .map_err(|_| format!("Invalid timestamp seconds: '{raw}'"))?;
            Ok(mins * 60.0 + secs)
        }
        3 => {
            let hours: f32 = parts[0]
                .parse()
                .map_err(|_| format!("Invalid timestamp hours: '{raw}'"))?;
            let mins: f32 = parts[1]
                .parse()
                .map_err(|_| format!("Invalid timestamp minutes: '{raw}'"))?;
            let secs: f32 = parts[2]
                .parse()
                .map_err(|_| format!("Invalid timestamp seconds: '{raw}'"))?;
            Ok(hours * 3600.0 + mins * 60.0 + secs)
        }
        _ => Err(format!("Invalid subtitle timestamp: '{raw}'")),
    }
}

fn parse_time_range_line(line: &str) -> Result<(f32, f32), String> {
    let (lhs, rhs) = line
        .split_once("-->")
        .ok_or_else(|| format!("Missing '-->' in cue timing line: '{line}'"))?;
    let start = parse_srt_vtt_timestamp(lhs.trim())?;
    let end = parse_srt_vtt_timestamp(rhs.trim())?;
    Ok((start, end.max(start)))
}

pub fn parse_srt(content: &str) -> Result<Vec<SubtitleCue>, String> {
    let lines = normalize_lines(content);
    let mut cues = Vec::new();
    let mut i = 0;

    while i < lines.len() {
        while i < lines.len() && lines[i].trim().is_empty() {
            i += 1;
        }
        if i >= lines.len() {
            break;
        }

        // Skip optional cue sequence number line if followed by a timing line.
        if !lines[i].contains("-->") {
            if i + 1 < lines.len() && lines[i + 1].contains("-->") {
                i += 1;
            } else {
                // Unrecognized block without timing line; skip until blank line.
                while i < lines.len() && !lines[i].trim().is_empty() {
                    i += 1;
                }
                continue;
            }
        }

        let (start, end) = parse_time_range_line(&lines[i])?;
        i += 1;

        let mut text_lines = Vec::new();
        while i < lines.len() && !lines[i].trim().is_empty() {
            text_lines.push(strip_angle_tags(&lines[i]));
            i += 1;
        }

        let text = text_lines.join("\n").trim().to_string();
        if !text.is_empty() {
            cues.push(SubtitleCue {
                start,
                end,
                text,
                words: Vec::new(),
            });
        }
    }

    Ok(cues)
}

pub fn parse_vtt(content: &str) -> Result<Vec<SubtitleCue>, String> {
    let lines = normalize_lines(content);
    let mut cues = Vec::new();
    let mut i = 0;

    // Skip WEBVTT header line and optional header metadata block.
    if i < lines.len() && lines[i].trim_start().starts_with("WEBVTT") {
        i += 1;
        while i < lines.len() && !lines[i].trim().is_empty() {
            i += 1;
        }
    }

    while i < lines.len() {
        while i < lines.len() && lines[i].trim().is_empty() {
            i += 1;
        }
        if i >= lines.len() {
            break;
        }

        let head = lines[i].trim();
        let is_vtt_block = |kw: &str| -> bool {
            head == kw
                || head
                    .strip_prefix(kw)
                    .is_some_and(|rest| rest.starts_with(char::is_whitespace))
        };
        if is_vtt_block("NOTE") || is_vtt_block("STYLE") || is_vtt_block("REGION") {
            while i < lines.len() && !lines[i].trim().is_empty() {
                i += 1;
            }
            continue;
        }

        // Optional cue identifier line before `-->`.
        if !lines[i].contains("-->") {
            if i + 1 < lines.len() && lines[i + 1].contains("-->") {
                i += 1;
            } else {
                while i < lines.len() && !lines[i].trim().is_empty() {
                    i += 1;
                }
                continue;
            }
        }

        let (start, end) = parse_time_range_line(&lines[i])?;
        i += 1;

        let mut text_lines = Vec::new();
        while i < lines.len() && !lines[i].trim().is_empty() {
            text_lines.push(strip_angle_tags(&lines[i]));
            i += 1;
        }

        let text = text_lines.join("\n").trim().to_string();
        if !text.is_empty() {
            cues.push(SubtitleCue {
                start,
                end,
                text,
                words: Vec::new(),
            });
        }
    }

    Ok(cues)
}

/// Parse ASS/SSA timestamp `H:MM:SS.cc` into seconds.
fn parse_ass_timestamp(raw: &str) -> Result<f32, String> {
    let trimmed = raw.trim();
    let parts: Vec<&str> = trimmed.split(':').collect();
    if parts.len() != 3 {
        return Err(format!("Invalid ASS timestamp: '{raw}'"));
    }
    let hours: f32 = parts[0]
        .parse()
        .map_err(|_| format!("Invalid ASS hours: '{raw}'"))?;
    let mins: f32 = parts[1]
        .parse()
        .map_err(|_| format!("Invalid ASS minutes: '{raw}'"))?;
    let secs: f32 = parts[2]
        .parse()
        .map_err(|_| format!("Invalid ASS seconds: '{raw}'"))?;
    Ok(hours * 3600.0 + mins * 60.0 + secs)
}

/// Extract karaoke duration in seconds from an ASS `{...}` override block if present.
fn extract_ass_karaoke_cs(block: &str) -> Option<u32> {
    let mut total_cs = 0u32;
    let mut found = false;
    let bytes = block.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 1;
            if i >= bytes.len() {
                break;
            }
            if bytes[i] == b'k' || bytes[i] == b'K' {
                i += 1;
                // Optional 'f' (fill) or 'o' (outline) karaoke modifier.
                if i < bytes.len() && (bytes[i] == b'f' || bytes[i] == b'o') {
                    i += 1;
                }
                let start_num = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i > start_num {
                    if let Ok(cs) = block[start_num..i].parse::<u32>() {
                        total_cs = total_cs.saturating_add(cs);
                        found = true;
                    }
                }
                continue;
            }
        }
        i += 1;
    }

    if found {
        Some(total_cs)
    } else {
        None
    }
}

fn parse_ass_text_and_karaoke(raw_text: &str, cue_start: f32, cue_end: f32) -> (String, Vec<SubtitleWord>) {
    let mut clean = String::with_capacity(raw_text.len());
    // (raw_segment_text_with_edges, start, end)
    let mut segments: Vec<(String, f32, f32)> = Vec::new();
    let mut has_karaoke = false;
    let mut cursor_t = cue_start;
    let mut pending_dur: Option<f32> = None;
    let mut seg_buf = String::new();

    let flush_segment = |buf: &mut String,
                         dur: Option<f32>,
                         cursor: &mut f32,
                         out: &mut Vec<(String, f32, f32)>| {
        let text = std::mem::take(buf);
        if let Some(d) = dur {
            let start = *cursor;
            let end = (start + d).min(cue_end.max(start));
            *cursor = end;
            if !text.is_empty() {
                out.push((text, start, end));
            }
        } else if !text.is_empty() {
            // Preserve leading text before the first `{\k...}` tag so it never disappears in word_highlight mode.
            out.push((text, *cursor, *cursor));
        }
    };

    let chars: Vec<char> = raw_text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '{' {
            if let Some(rel_end) = chars[i + 1..].iter().position(|&c| c == '}') {
                let block: String = chars[i + 1..i + 1 + rel_end].iter().collect();
                if let Some(cs) = extract_ass_karaoke_cs(&block) {
                    has_karaoke = true;
                    flush_segment(&mut seg_buf, pending_dur, &mut cursor_t, &mut segments);
                    pending_dur = Some(cs as f32 * 0.01);
                }
                i = i + 1 + rel_end + 1;
                continue;
            }
        }

        if chars[i] == '\\' && i + 1 < chars.len() {
            match chars[i + 1] {
                'N' | 'n' => {
                    clean.push('\n');
                    seg_buf.push('\n');
                    i += 2;
                    continue;
                }
                'h' => {
                    clean.push(' ');
                    seg_buf.push(' ');
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }

        clean.push(chars[i]);
        seg_buf.push(chars[i]);
        i += 1;
    }

    flush_segment(&mut seg_buf, pending_dur, &mut cursor_t, &mut segments);

    let words = if has_karaoke {
        let mut out: Vec<SubtitleWord> = Vec::new();
        let mut prev_ended_with_space = false;
        for (seg_text, start, end) in segments {
            let starts_with_space = seg_text
                .chars()
                .next()
                .is_some_and(char::is_whitespace);
            let ends_with_space = seg_text
                .chars()
                .last()
                .is_some_and(char::is_whitespace);
            let trimmed = seg_text.trim();
            if trimmed.is_empty() {
                if !out.is_empty() {
                    prev_ended_with_space = true;
                }
                continue;
            }
            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            if parts.len() <= 1 {
                let space_before = !out.is_empty() && (prev_ended_with_space || starts_with_space);
                out.push(SubtitleWord {
                    text: trimmed.to_string(),
                    start,
                    end,
                    space_before,
                });
            } else {
                let total_chars: usize = parts.iter().map(|p| p.chars().count().max(1)).sum();
                let seg_dur = (end - start).max(0.0);
                let mut cur = start;
                for (p_idx, part) in parts.iter().enumerate() {
                    let w = part.chars().count().max(1) as f32 / total_chars as f32;
                    let w_end = cur + seg_dur * w;
                    let space_before = if p_idx == 0 {
                        !out.is_empty() && (prev_ended_with_space || starts_with_space)
                    } else {
                        true
                    };
                    out.push(SubtitleWord {
                        text: (*part).to_string(),
                        start: cur,
                        end: w_end,
                        space_before,
                    });
                    cur = w_end;
                }
            }
            prev_ended_with_space = ends_with_space;
        }
        out
    } else {
        Vec::new()
    };

    (clean.trim().to_string(), words)
}

pub fn parse_ass(content: &str) -> Result<Vec<SubtitleCue>, String> {
    let lines = normalize_lines(content);
    let mut cues = Vec::new();
    let mut in_events = !lines.iter().any(|l| l.trim().starts_with('['));

    let mut start_idx = 1usize;
    let mut end_idx = 2usize;
    let mut text_idx = 9usize;
    let mut field_count = 10usize;

    for line in &lines {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with(';') {
            continue;
        }
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            in_events = trimmed.eq_ignore_ascii_case("[Events]");
            continue;
        }
        if !in_events {
            continue;
        }

        if let Some(rest) = trimmed.strip_prefix("Format:") {
            let cols: Vec<&str> = rest.split(',').map(|c| c.trim()).collect();
            if !cols.is_empty() {
                field_count = cols.len();
                for (idx, col) in cols.iter().enumerate() {
                    if col.eq_ignore_ascii_case("Start") {
                        start_idx = idx;
                    } else if col.eq_ignore_ascii_case("End") {
                        end_idx = idx;
                    } else if col.eq_ignore_ascii_case("Text") {
                        text_idx = idx;
                    }
                }
            }
            continue;
        }

        if let Some(rest) = trimmed.strip_prefix("Dialogue:") {
            let parts: Vec<&str> = rest.splitn(field_count.max(1), ',').collect();
            if parts.len() <= start_idx.max(end_idx).max(text_idx) {
                continue;
            }
            let start = parse_ass_timestamp(parts[start_idx])?;
            let end = parse_ass_timestamp(parts[end_idx])?.max(start);
            let (text, words) = parse_ass_text_and_karaoke(parts[text_idx], start, end);
            if !text.is_empty() {
                cues.push(SubtitleCue {
                    start,
                    end,
                    text,
                    words,
                });
            }
        }
    }

    Ok(cues)
}

/// Compute per-word active/spoken state at timestamp `t` (seconds).
/// Uses explicit karaoke `cue.words` timings when available, falling back
/// to proportional character-length distribution across `[cue.start, cue.end]`.
pub fn compute_word_highlights(cue: &SubtitleCue, t: f32) -> Vec<WordHighlight> {
    if !cue.words.is_empty() {
        return cue
            .words
            .iter()
            .map(|w| {
                let dur = (w.end - w.start).max(1e-5);
                let progress = ((t - w.start) / dur).clamp(0.0, 1.0);
                WordHighlight {
                    text: w.text.clone(),
                    start: w.start,
                    end: w.end,
                    active: t >= w.start && t < w.end,
                    spoken: t >= w.start,
                    progress,
                    space_before: w.space_before,
                }
            })
            .collect();
    }

    let tokens: Vec<&str> = cue.text.split_whitespace().collect();
    if tokens.is_empty() {
        return Vec::new();
    }

    let total_weight: usize = tokens.iter().map(|tok| tok.chars().count().max(1)).sum();
    let total_dur = (cue.end - cue.start).max(0.0);
    let mut cursor = cue.start;
    let mut out = Vec::with_capacity(tokens.len());

    for (idx, tok) in tokens.iter().enumerate() {
        let weight = tok.chars().count().max(1) as f32 / total_weight as f32;
        let w_end = if idx + 1 == tokens.len() {
            cue.end.max(cursor)
        } else {
            cursor + total_dur * weight
        };
        let dur = (w_end - cursor).max(1e-5);
        let progress = ((t - cursor) / dur).clamp(0.0, 1.0);
        out.push(WordHighlight {
            text: (*tok).to_string(),
            start: cursor,
            end: w_end,
            active: t >= cursor && t < w_end,
            spoken: t >= cursor,
            progress,
            space_before: idx > 0,
        });
        cursor = w_end;
    }

    out
}

/// Half-open `[start, end)` active cue selection so adjacent cues `[0,2]` and `[2,4]`
/// never double-draw on their shared boundary `t = 2.0`.
pub fn active_cues(cues: &[SubtitleCue], t: f32) -> Vec<&SubtitleCue> {
    cues.iter()
        .filter(|c| t >= c.start && (t < c.end || (c.end == c.start && (t - c.start).abs() < 1e-5)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_open_boundary_math_angles_vtt_ids_and_karaoke_spacing() {
        // Adjacent cues [0,2] and [2,4] must NOT overlap at t=2.0.
        let srt = "1\n00:00:00,000 --> 00:00:02,000\nx < 10 and y > 5 <b>ok</b>\n\n2\n00:00:02,000 --> 00:00:04,000\nSecond\n";
        let cues = parse_srt(srt).unwrap();
        assert_eq!(cues[0].text, "x < 10 and y > 5 ok");
        let at_2 = active_cues(&cues, 2.0);
        assert_eq!(at_2.len(), 1);
        assert_eq!(at_2[0].text, "Second");

        // VTT cue identifier named NOTEBOOK must not be dropped as a NOTE block.
        let vtt = "WEBVTT\n\nNOTE this is a comment\n\nNOTEBOOK\n00:00.000 --> 00:01.000\nKeep me <00:00.500>now\n";
        let vcues = parse_vtt(vtt).unwrap();
        assert_eq!(vcues.len(), 1);
        assert_eq!(vcues[0].text, "Keep me now");

        // ASS karaoke preserves leading text and joins syllables / CJK without phantom spaces.
        let ass = "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: 0,0:00:00.00,0:00:03.00,Default,,0,0,0,,Lead: {\\k20}Hel{\\k30}lo {\\k20}\u{4F60}{\\k30}\u{597D}\n";
        let acues = parse_ass(ass).unwrap();
        assert_eq!(acues.len(), 1);
        let words = &acues[0].words;
        assert_eq!(words.len(), 5);
        assert_eq!(words[0].text, "Lead:");
        assert_eq!(words[1].text, "Hel");
        assert!(words[1].space_before);
        assert_eq!(words[2].text, "lo");
        assert!(!words[2].space_before);
        assert_eq!(words[3].text, "\u{4F60}");
        assert!(words[3].space_before);
        assert_eq!(words[4].text, "\u{597D}");
        assert!(!words[4].space_before);
    }

    #[test]
    fn huge_karaoke_tags_saturate_without_overflow() {
        assert_eq!(
            extract_ass_karaoke_cs("\\k3000000000\\k3000000000"),
            Some(u32::MAX)
        );
        let ass = "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,{\\k3000000000\\kf3000000000}Hello {\\k50}World\n";
        let cues = parse_ass(ass).expect("parse_ass should succeed");
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].text, "Hello World");
        assert_eq!(cues[0].words.len(), 2);
        assert!(cues[0].words[0].end <= cues[0].end + 1e-5);
    }
}
