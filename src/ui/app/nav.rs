//! Scrolling the feed, jumping between your messages and selecting text with the mouse.

use crossterm::event::{MouseButton, MouseEvent, MouseEventKind};

use super::text::strip_marks;
use super::{App, Selection};
use crate::ui::format::send_to_clipboard;
use crate::ui::overlay::Overlay;

impl App {
    /// Alt-↑/↓ or Ctrl-↑/↓: scroll to the start of one of your messages
    /// and highlight its band, so the jump is visible even in a short feed.
    pub(super) fn jump_message(&mut self, step: isize) {
        let width = self.feed_area.width as usize;
        let height = self.feed_area.height as usize;
        let total = self.feed.lines(width.max(16)).len();
        self.scroll = self.scroll.min(total.saturating_sub(height));
        let top = total.saturating_sub(height + self.scroll);
        let marks = self.feed.user_marks().to_vec();
        let target = if step < 0 {
            marks
                .iter()
                .enumerate()
                .rev()
                .find(|(_, mark)| **mark < top)
        } else {
            marks.iter().enumerate().find(|(_, mark)| **mark > top)
        };
        match target {
            Some((index, &mark)) => {
                self.scroll = total.saturating_sub(height + mark);
                self.focused_message = Some(index);
            }
            None if step > 0 => {
                self.focused_message = None;
                if self.scroll > 0 {
                    self.scroll = 0;
                }
            }
            None => {
                self.focused_message = None;
                self.flash("No earlier message of yours");
            }
        }
    }

    pub(super) fn scroll_up(&mut self, n: usize) {
        self.scroll = self.scroll.saturating_add(n);
    }

    pub(super) fn scroll_down(&mut self, n: usize) {
        self.scroll = self.scroll.saturating_sub(n);
    }

    pub(super) fn on_mouse(&mut self, mouse: MouseEvent) {
        if matches!(self.overlay, Overlay::Image(_)) {
            match mouse.kind {
                MouseEventKind::ScrollUp => self.viewer_zoom(true),
                MouseEventKind::ScrollDown => self.viewer_zoom(false),
                _ => {}
            }
            return;
        }
        self.focused_message = None;
        match mouse.kind {
            MouseEventKind::ScrollUp => self.scroll_up(3),
            MouseEventKind::ScrollDown => self.scroll_down(3),
            MouseEventKind::Down(MouseButton::Left) => {
                if let Some(index) = self.image_hit(mouse.column, mouse.row) {
                    self.open_image_viewer_at(Some(index));
                    return;
                }
                if let Some(point) = self.feed_point(mouse.column, mouse.row) {
                    self.selection = Some(Selection {
                        anchor: point,
                        head: point,
                    });
                }
            }
            MouseEventKind::Drag(MouseButton::Left) => {
                if let Some(point) = self.feed_point(mouse.column, mouse.row)
                    && let Some(selection) = &mut self.selection
                {
                    selection.head = point;
                }
            }
            MouseEventKind::Up(MouseButton::Left) => {
                if let Some(selection) = self.selection.take()
                    && selection.anchor != selection.head
                {
                    self.copy_selection(selection);
                }
            }
            _ => {}
        }
    }

    fn feed_point(&self, column: u16, row: u16) -> Option<(usize, usize)> {
        let area = self.feed_area;
        if column < area.x
            || column >= area.x + area.width
            || row < area.y
            || row >= area.y + area.height
        {
            return None;
        }
        let row = (row - area.y) as usize;
        if row < self.view_pad {
            return None;
        }
        let index = self.view_start + row - self.view_pad;
        Some((index, (column - area.x) as usize))
    }

    fn copy_selection(&mut self, selection: Selection) {
        let ((first, start), (last, end)) = selection.ordered();
        let width = self.feed_area.width as usize;
        let lines = self.feed.lines(width.max(16));
        if lines.is_empty() {
            return;
        }
        let last = last.min(lines.len() - 1);
        let mut parts = Vec::new();
        for (i, line) in lines.iter().enumerate().take(last + 1).skip(first) {
            let text = if i == first && i == last {
                line.slice(start, end)
            } else if i == first {
                line.slice(start, usize::MAX)
            } else if i == last {
                line.slice(0, end)
            } else {
                line.slice(0, usize::MAX)
            };
            parts.push(strip_marks(&text));
        }
        let text = parts.join("\n").trim_end().to_string();
        if text.is_empty() {
            return;
        }
        send_to_clipboard(&text);
        self.flash(format!("Copied {} characters", text.chars().count()));
    }
}
