use super::*;

impl App {
    pub(in crate::ui) fn render(&mut self, frame: &mut Frame) {
        let area = frame.area();
        let width = area.width as usize;
        self.image_placements.clear();
        self.image_hits.clear();
        if area.height < 6 || width < 20 {
            frame.render_widget(Paragraph::new("rh: the terminal is too small"), area);
            return;
        }

        if matches!(self.overlay, Overlay::Image(_)) {
            let Overlay::Image(mut viewer) = std::mem::replace(&mut self.overlay, Overlay::None)
            else {
                return;
            };
            viewer.render(
                frame,
                area,
                &mut self.image_store,
                &mut self.image_placements,
            );
            self.overlay = Overlay::Image(viewer);
            return;
        }

        if self.overlay.is_open() {
            let max = area.height.saturating_sub(2).max(4);
            let height = self.overlay.height(max).max(4);
            let rows = Layout::vertical([
                Constraint::Min(1),
                Constraint::Length(1),
                Constraint::Length(height),
            ])
            .split(area);
            self.feed_area = rows[0];
            let text = self.visible_feed(width);
            frame.render_widget(Paragraph::new(text), rows[0]);
            self.overlay.render(frame, rows[2]);
            return;
        }

        let input_rows = self.input.visual_rows(width.saturating_sub(2));
        let cursor_row = input_rows
            .iter()
            .position(|row| row.cursor.is_some())
            .unwrap_or(0);
        let input_h = if self.search.is_some() {
            1
        } else {
            input_rows.len().clamp(1, 12) as u16
        };
        let busy = self.busy();
        let activity_h = self.activity_height();
        let menu_h = self.menu_height();
        let bottom = if menu_h > 0 { menu_h } else { 1 };
        let pending = self.pending_images();
        let attachments_h = if pending.is_empty() {
            0
        } else {
            image::THUMB_ROWS
        };
        let rows = Layout::vertical([
            Constraint::Min(1),
            Constraint::Length(1),
            Constraint::Length(if busy { activity_h + 1 } else { 0 }),
            Constraint::Length(1),
            Constraint::Length(attachments_h),
            Constraint::Length(input_h),
            Constraint::Length(1),
            Constraint::Length(bottom),
        ])
        .split(area);

        self.feed_area = rows[0];
        let text = self.visible_feed(width);
        frame.render_widget(Paragraph::new(text), rows[0]);

        if busy {
            let mark = TextLine::from(TextSpan::styled(" ┆", line::rule()));
            frame.render_widget(Paragraph::new(mark), rows[1]);
            let lines = self.activity(width);
            frame.render_widget(Paragraph::new(lines), rows[2]);
        }

        let shell = self.shell_mode();
        let rule_style = if shell { line::shell() } else { line::rule() };
        let rule = TextLine::from(TextSpan::styled("─".repeat(width), rule_style));
        frame.render_widget(Paragraph::new(rule.clone()), rows[3]);
        if attachments_h > 0 {
            let feed_count = self.feed.image_count();
            self.render_pending_images(frame, rows[4], &pending, feed_count);
        }
        if self.search.is_some() {
            self.render_search(frame, rows[5]);
        } else {
            self.render_input(frame, rows[5], &input_rows, cursor_row, shell);
        }
        frame.render_widget(Paragraph::new(rule), rows[6]);

        if menu_h > 0 {
            let lines = self.menu_lines(width);
            frame.render_widget(Paragraph::new(lines), rows[7]);
        } else {
            let footer = self.footer(width);
            frame.render_widget(Paragraph::new(footer), rows[7]);
        }
    }

    fn visible_feed(&mut self, width: usize) -> Vec<TextLine<'static>> {
        let height = self.feed_area.height as usize;
        let selection = self.selection.map(Selection::ordered);
        let (matches, current, query_len) = match &self.search {
            Some(search) => (
                search.matches.clone(),
                search.current(),
                search.query.chars().count(),
            ),
            None => (Vec::new(), None, 0),
        };
        let band = self
            .focused_message
            .and_then(|index| self.feed.user_band_at(index));
        let lines = self.feed.lines(width);
        let total = lines.len();
        self.scroll = self.scroll.min(total.saturating_sub(height));
        if let Some((line, _)) = current {
            let start = total.saturating_sub(height + self.scroll);
            if line < start || line >= start + height {
                let desired = line.saturating_sub(height / 2);
                self.scroll = total.saturating_sub(desired + height);
            }
        }
        let start = total.saturating_sub(height + self.scroll);
        self.view_start = start;
        let end = (start + height).min(total);
        let pad = height.saturating_sub(end - start);
        self.view_pad = pad;
        let mut out: Vec<TextLine<'static>> = std::iter::repeat_with(TextLine::default)
            .take(pad)
            .collect();
        out.extend(lines[start..end].iter().enumerate().map(|(offset, line)| {
            let index = start + offset;
            let focused = band.is_some_and(|(first, last)| index >= first && index < last);
            to_text_line(
                line, selection, index, &matches, query_len, current, focused,
            )
        }));
        let thumbs: Vec<(usize, usize, usize)> = lines[start..end]
            .iter()
            .enumerate()
            .flat_map(|(offset, line)| {
                line.thumbs
                    .iter()
                    .map(move |&(col, image_index)| (offset, col, image_index))
            })
            .collect();
        let feed_images = self.feed.images();
        for (offset, col, image_index) in thumbs {
            let Some(image) = feed_images.get(image_index) else {
                continue;
            };
            let x = self.feed_area.x + col as u16;
            let y = self.feed_area.y + (pad + offset) as u16;
            let bottom = self.feed_area.y + self.feed_area.height;
            if y >= bottom || x >= self.feed_area.x + self.feed_area.width {
                continue;
            }
            let visible_h = image::THUMB_ROWS.min(bottom - y);
            self.image_hits.push(image::Hit::new(
                x,
                y,
                image::THUMB_COLS,
                visible_h,
                image_index,
            ));
            if visible_h == image::THUMB_ROWS
                && x.saturating_add(image::THUMB_COLS) <= self.feed_area.x + self.feed_area.width
            {
                self.image_placements
                    .push(image::Placement::thumbnail(image.clone(), x, y));
            }
        }
        if self.scroll > 0 && !out.is_empty() {
            let hint = format!("  ↓ {} newer lines · PgDn or Ctrl-End", self.scroll);
            *out.last_mut().expect("a visible line") =
                TextLine::from(TextSpan::styled(line::cut(&hint, width), line::dim()));
        }
        out
    }

    fn render_pending_images(
        &mut self,
        frame: &mut Frame,
        area: Rect,
        images: &[image::ImageRef],
        base: usize,
    ) {
        if images.is_empty() || area.height == 0 {
            return;
        }
        let pitch = image::THUMB_COLS + image::THUMB_GAP;
        let cap = (((area.width + image::THUMB_GAP) / pitch) as usize)
            .max(1)
            .min(images.len());
        let shown = &images[..cap];
        let mut lines = Vec::new();
        for row in 0..image::THUMB_ROWS as usize {
            let mut spans = Vec::new();
            for (i, image) in shown.iter().enumerate() {
                if i > 0 {
                    spans.push(TextSpan::styled(
                        " ".repeat(image::THUMB_GAP as usize),
                        Style::default(),
                    ));
                }
                for span in image::thumb_row(image, row) {
                    spans.push(TextSpan::styled(span.text, span.style));
                }
            }
            lines.push(TextLine::from(spans));
        }
        frame.render_widget(Paragraph::new(lines), area);
        if area.height < image::THUMB_ROWS {
            return;
        }
        for (i, image) in shown.iter().enumerate() {
            let x = area.x + i as u16 * pitch;
            if x.saturating_add(image::THUMB_COLS) > area.x + area.width {
                break;
            }
            self.image_hits.push(image::Hit::new(
                x,
                area.y,
                image::THUMB_COLS,
                image::THUMB_ROWS,
                base + i,
            ));
            self.image_placements
                .push(image::Placement::thumbnail(image.clone(), x, area.y));
        }
    }

    fn render_search(&mut self, frame: &mut Frame, area: Rect) {
        let search = self
            .search
            .as_ref()
            .expect("the search row is only drawn while searching");
        let line = TextLine::from(vec![
            TextSpan::styled("⌕ ", line::accent()),
            TextSpan::styled("search: ", line::dim()),
            TextSpan::styled(search.query.clone(), Style::default()),
        ]);
        frame.render_widget(Paragraph::new(line), area);
        let x = area.x
            + (2 + 8 + line::width(&search.query)).min(area.width.saturating_sub(1) as usize)
                as u16;
        frame.set_cursor_position((x, area.y));
    }

    fn shell_mode(&self) -> bool {
        self.input.text().starts_with('!')
    }

    fn render_input(
        &mut self,
        frame: &mut Frame,
        area: Rect,
        rows: &[input::Visual],
        cursor_row: usize,
        shell: bool,
    ) {
        let height = area.height as usize;
        let from = cursor_row.saturating_sub(height.saturating_sub(1));
        let mark = if shell {
            TextSpan::styled("! ", line::shell().add_modifier(Modifier::BOLD))
        } else {
            TextSpan::styled("› ", line::accent())
        };
        let mut lines = Vec::new();
        if self.input.is_blank() && rows.len() == 1 {
            let hint = if self.busy() {
                "Write to the model; it reads this before its next step"
            } else {
                "Ask anything · / commands · @ files"
            };
            let mut line = TextLine::from(mark.clone());
            line.push_span(TextSpan::styled(
                line::cut(hint, area.width.saturating_sub(2) as usize),
                line::dim(),
            ));
            lines.push(line);
        } else {
            for (i, row) in rows.iter().enumerate().skip(from).take(height) {
                let mut line = TextLine::from(if i == 0 {
                    mark.clone()
                } else {
                    TextSpan::styled("  ", Style::default())
                });
                line.push_span(TextSpan::styled(row.text.clone(), line::text()));
                lines.push(line);
            }
        }
        frame.render_widget(Paragraph::new(lines), area);

        let col = rows.get(cursor_row).and_then(|row| row.cursor).unwrap_or(0);
        let x = area.x + 2 + col.min(area.width.saturating_sub(3) as usize) as u16;
        let y = area.y + cursor_row.saturating_sub(from) as u16;
        if !self.overlay.is_open() {
            frame.set_cursor_position((x, y));
        }
    }

    fn menu_height(&self) -> u16 {
        let Some(menu) = &self.menu else {
            return 0;
        };
        let rows = menu.completion.items.len().min(8);
        let more = usize::from(menu.completion.items.len() > 8);
        (rows + more) as u16
    }

    fn menu_lines(&self, width: usize) -> Vec<TextLine<'static>> {
        let Some(menu) = &self.menu else {
            return Vec::new();
        };
        let items = &menu.completion.items;
        let total = items.len();
        let count = total.min(8);
        let start = menu
            .at
            .saturating_sub(count / 2)
            .min(total.saturating_sub(count));
        let label_w = (items
            .iter()
            .map(|i| line::width(&i.label))
            .max()
            .unwrap_or(0)
            + 3)
        .min(40)
        .min(width.saturating_sub(4).max(10));
        let mut lines: Vec<TextLine<'static>> = items
            .iter()
            .enumerate()
            .skip(start)
            .take(count)
            .map(|(pos, item)| {
                let selected = pos == menu.at;
                let mut line = TextLine::from(TextSpan::styled(
                    if selected { " ❯ " } else { "   " },
                    line::accent_plain(),
                ));
                let label = line::cut(&item.label, label_w.saturating_sub(1).max(1));
                let style = if selected {
                    line::accent()
                } else {
                    Style::default()
                };
                line.push_span(TextSpan::styled(
                    format!("{label:<width$}", width = label_w),
                    style,
                ));
                if !item.desc.is_empty() && width.saturating_sub(label_w + 4) >= 12 {
                    line.push_span(TextSpan::styled(
                        line::cut(&item.desc, width.saturating_sub(label_w + 4)),
                        if selected {
                            line::accent_plain()
                        } else {
                            line::dim()
                        },
                    ));
                }
                line
            })
            .collect();
        if total > 8 {
            lines.push(TextLine::from(TextSpan::styled(
                format!("   {} of {} · ↑↓ for more", menu.at + 1, total),
                line::dim(),
            )));
        }
        lines
    }

    fn live_lines(&self) -> Vec<&str> {
        let lines: Vec<&str> = self
            .live_tail
            .lines()
            .filter(|line| !line.trim().is_empty())
            .collect();
        lines[lines.len().saturating_sub(4)..].to_vec()
    }

    fn activity_height(&self) -> u16 {
        if !self.busy() {
            return 0;
        }
        let mut height = 1;
        if matches!(self.phase, Phase::Running { .. }) {
            height += 1 + self.live_lines().len();
        }
        height += self.queue.len().min(3);
        height.min(9) as u16
    }

    pub(super) fn activity(&self, width: usize) -> Vec<TextLine<'static>> {
        let now = Instant::now();
        let elapsed = self
            .turn_start
            .map(|start| start.elapsed())
            .unwrap_or_default();
        let phase = elapsed.as_secs_f64();
        let pulse = 0.5 + 0.5 * (phase * std::f64::consts::TAU / 2.6).sin();
        let dot = line::blend(
            line::dim().fg.unwrap_or(theme::current().text),
            theme::current().accent,
            0.35 + 0.65 * pulse,
        );
        let (doing, tail_extra) = match &self.phase {
            Phase::Retrying { until, text } => {
                let left = until.saturating_duration_since(now).as_secs();
                (format!("Retrying in {left}s · {text}"), None)
            }
            Phase::Running { command, .. } => ("Running".to_string(), Some(command.clone())),
            Phase::Writing => ("Writing".to_string(), None),
            Phase::Thinking => {
                if self.last_event.elapsed() > Duration::from_secs(5) {
                    let host = if self.host.is_empty() {
                        "the model".to_string()
                    } else {
                        self.host.clone()
                    };
                    (format!("Waiting for {host} to answer"), None)
                } else {
                    ("Thinking".to_string(), None)
                }
            }
            Phase::Idle => return Vec::new(),
        };
        let mut spans = vec![TextSpan::styled(" ● ", Style::new().fg(dot))];
        for span in line::shimmer(&format!("{doing}…"), line::text(), phase) {
            spans.push(TextSpan::styled(span.text, span.style));
        }
        let tokens = self.streamed / 4;
        let mut tail = format!("  {}", duration(elapsed));
        if let Phase::Running { started, .. } = &self.phase {
            if self.watch {
                let quiet = self.last_output.elapsed();
                tail.push_str(&format!(
                    " · quiet {} / {}",
                    duration(quiet),
                    watch_limit(self.stall)
                ));
                if let Some((kind, at)) = self.watch_armed {
                    let left = self.react.saturating_sub(at.elapsed().as_secs());
                    tail.push_str(&format!(" · suspicious: {}, {}s", kind.label(), left));
                }
            } else {
                let check_in = self
                    .check_interval
                    .saturating_sub(started.elapsed().as_secs());
                tail.push_str(&format!(" · check in {check_in}s"));
            }
        }
        if tokens > 0 {
            tail.push_str(&format!(" · ↓ {} tokens", tokens_text(tokens as u64)));
        }
        tail.push_str(" · esc to interrupt · ctrl+enter steers");
        spans.push(TextSpan::styled(tail, line::dim()));
        let mut lines = vec![TextLine::from(spans)];

        if let Some(command) = tail_extra {
            let started = match &self.phase {
                Phase::Running { started, .. } => started.elapsed(),
                _ => Duration::ZERO,
            };
            let first = command.lines().next().unwrap_or("");
            let line = TextLine::from(vec![
                TextSpan::styled(" │  ", line::rule()),
                TextSpan::styled("$ ", line::shell()),
                TextSpan::styled(line::cut(first, width.saturating_sub(12)), Style::default()),
                TextSpan::styled(format!(" · {}", duration(started)), line::dim()),
            ]);
            lines.push(line);
            for text in self.live_lines() {
                let mut line = TextLine::from(TextSpan::styled(" │    ", line::rule()));
                line.push_span(TextSpan::styled(
                    line::cut(text, width.saturating_sub(6)),
                    line::dim(),
                ));
                lines.push(line);
            }
        }
        for (i, queued) in self.queue.labels(3).iter().enumerate() {
            let first = queued.lines().next().unwrap_or("");
            let last = i + 1 == self.queue.len().min(3);
            let mut line = TextLine::from(vec![
                TextSpan::styled(" │  ", line::rule()),
                TextSpan::styled("↳ ", line::accent_plain()),
                TextSpan::styled(line::cut(first, width.saturating_sub(50)), line::dim()),
                TextSpan::styled(" · goes in after this step · ctrl+enter now", line::dim()),
            ]);
            if last && width > 40 {
                line.push_span(TextSpan::styled(" · ↑ takes it back", line::dim()));
            }
            lines.push(line);
        }
        lines
    }

    pub(super) fn footer(&self, width: usize) -> TextLine<'static> {
        let mut left = format!("  {}", self.model);
        if let Some(effort) = &self.effort
            && !effort.is_empty()
        {
            left.push_str(&format!(" · {effort}"));
        }
        let flash = match &self.flash {
            Some((text, until)) if Instant::now() < *until => Some(text.clone()),
            _ => None,
        };
        let search_hint = self.search.as_ref().map(|search| {
            if search.query.is_empty() {
                "type to search".to_string()
            } else if search.matches.is_empty() {
                "no match".to_string()
            } else {
                format!(
                    "{} of {} · enter/n older · N newer · esc close",
                    search.at + 1,
                    search.matches.len()
                )
            }
        });
        let hint = search_hint.clone().unwrap_or_else(|| {
            if self.busy() {
                "enter: after this step · ctrl+enter: now".to_string()
            } else if self.shell_mode() {
                "! shell · runs here, the model does not see it".to_string()
            } else {
                "? for shortcuts".to_string()
            }
        });
        let limit = self.context_limit().filter(|limit| *limit > 0);
        let compact = limit
            .map(|limit| {
                format!(
                    "{}%",
                    (self.context as f64 / limit as f64 * 100.0).round() as u64
                )
            })
            .unwrap_or_else(|| "-".to_string());
        let window = if self.window > 0 {
            short_tokens(self.window)
        } else {
            "?".to_string()
        };
        let mut segments = vec![
            format!("context {}/{}", short_tokens(self.context), window),
            format!("compact {compact}"),
            format!("cache {}", short_percent(self.cache)),
            format!("reuse {}", short_percent(self.reuse)),
        ];
        if self.turn > 0 {
            segments.push(format!("turn {}", self.turn));
        }
        // Longest prefix of the diagnostics first; narrower terminal widths drop
        // trailing segments (turn, reuse, cache, compact) before hiding the stats.
        let variants: Vec<String> = (1..=segments.len())
            .rev()
            .map(|n| segments[..n].join(" · "))
            .collect();

        let hint_style = if search_hint.is_some() {
            line::dim()
        } else if flash.is_some() {
            line::warn()
        } else {
            line::dim()
        };
        let left_w = line::width(&left);
        let hint_w = line::width(&hint);
        let mut selected = None;
        for variant in &variants {
            let right_w = line::width(variant);
            if left_w + 3 + right_w + 2 <= width {
                selected = Some((variant, right_w));
                break;
            }
        }
        let Some((right_text, right_w)) = selected else {
            // No room for the model plus stats: keep the diagnostics alone.
            if let Some(variant) = variants.iter().find(|v| line::width(v) <= width) {
                return TextLine::from(TextSpan::styled(variant.clone(), line::dim()));
            }
            return TextLine::from(TextSpan::styled(line::cut(&left, width), line::dim()));
        };
        let show_hint = !hint.is_empty() && left_w + 3 + hint_w + 2 + right_w <= width;
        let mut spans = vec![TextSpan::styled(left, line::dim())];
        if show_hint {
            spans.push(TextSpan::styled(format!("   {hint}"), hint_style));
        }
        let used = left_w + 3 + if show_hint { hint_w } else { 0 };
        let pad = width.saturating_sub(used + right_w);
        spans.push(TextSpan::styled(" ".repeat(pad), Style::default()));
        spans.push(TextSpan::styled(right_text.clone(), line::dim()));
        TextLine::from(spans)
    }
}

/// Compact token count for the footer: `133000` -> `133k`, `1000000` -> `1M`.
fn short_tokens(n: u64) -> String {
    if n < 1_000 {
        return n.to_string();
    }
    let (value, suffix) = if n < 1_000_000 {
        (n as f64 / 1_000.0, "k")
    } else {
        (n as f64 / 1_000_000.0, "M")
    };
    if value >= 100.0 || (value - value.round()).abs() < 0.05 {
        format!("{}{suffix}", value.round() as u64)
    } else {
        format!("{value:.1}{suffix}")
    }
}

/// One-decimal percentage; `-` means unknown, distinct from a real `0.0%`.
fn short_percent(value: Option<f64>) -> String {
    match value {
        Some(value) => format!("{:.1}%", value.clamp(0.0, 1.0) * 100.0),
        None => "-".to_string(),
    }
}
