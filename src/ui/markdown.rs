//! Markdown for the feed: headings, lists, quotes, rules, inline styles and
//! fenced code, rendered to styled lines without syntax highlighting.

use pulldown_cmark::{CodeBlockKind, Event, HeadingLevel, Options, Parser, Tag, TagEnd};
use ratatui::style::{Modifier, Style};

use crate::ui::line::{self, LogLine, Span};

/// Renders Markdown to lines `width` cells wide.
pub fn render(text: &str, width: usize) -> Vec<LogLine> {
    let mut r = Renderer {
        width: width.max(8),
        out: Vec::new(),
        inline: Vec::new(),
        fmt: Fmt::default(),
        quote: 0,
        lists: Vec::new(),
        item: None,
        heading: None,
        code: None,
        table: false,
    };
    let mut options = Options::empty();
    options.insert(Options::ENABLE_STRIKETHROUGH);
    options.insert(Options::ENABLE_TASKLISTS);
    options.insert(Options::ENABLE_TABLES);
    for event in Parser::new_ext(text, options) {
        r.event(event);
    }
    r.finish()
}

#[derive(Clone, Copy, Default)]
struct Fmt {
    strong: bool,
    emphasis: bool,
    strike: bool,
    link: bool,
}

/// An open list item: its indentation and its marker.
struct Item {
    lead: Vec<Span>,
    rest: Vec<Span>,
}

struct Renderer {
    width: usize,
    out: Vec<LogLine>,
    inline: Vec<Span>,
    fmt: Fmt,
    quote: usize,
    /// One counter per open list; `None` for a bullet list.
    lists: Vec<Option<u64>>,
    item: Option<Item>,
    heading: Option<HeadingLevel>,
    /// Language of the open fenced code block (empty when there is none).
    code: Option<String>,
    table: bool,
}

impl Renderer {
    fn event(&mut self, event: Event<'_>) {
        match event {
            Event::Start(tag) => self.start(tag),
            Event::End(tag) => self.end(tag),
            Event::Text(text) => {
                if self.code.is_some() {
                    self.code_lines(&text);
                } else {
                    self.text(&text);
                }
            }
            Event::Code(text) => {
                self.inline.push(Span::new(format!(" {text} "), line::code()));
            }
            Event::InlineMath(text) | Event::DisplayMath(text) => {
                self.inline.push(Span::new(format!(" ${text}$ "), line::code()));
            }
            Event::SoftBreak => self.inline.push(Span::new(" ", Style::default())),
            Event::HardBreak => self.inline.push(Span::new("\n", Style::default())),
            Event::Rule => {
                self.flush_paragraph();
                let rule = "─".repeat(self.width.saturating_sub(self.quote * 2));
                self.block_line(vec![Span::new(rule, line::dim())], &[], &[]);
                self.gap();
            }
            Event::TaskListMarker(done) => {
                self.inline.push(Span::new(if done { "☑ " } else { "☐ " }, line::dim()));
            }
            Event::Html(_) | Event::InlineHtml(_) | Event::FootnoteReference(_) => {}
        }
    }

    fn start(&mut self, tag: Tag<'_>) {
        match tag {
            Tag::Paragraph => self.begin(),
            Tag::Heading { level, .. } => {
                self.flush_paragraph();
                self.heading = Some(level);
                self.begin();
            }
            Tag::BlockQuote(_) => {
                self.flush_paragraph();
                self.quote += 1;
            }
            Tag::CodeBlock(kind) => {
                self.flush_paragraph();
                let lang = match kind {
                    CodeBlockKind::Fenced(lang) => lang.to_string(),
                    CodeBlockKind::Indented => String::new(),
                };
                let lang = lang.trim().to_string();
                if !lang.is_empty() {
                    self.gap();
                    let mut prefix = self.quote_prefix();
                    prefix.push(Span::new("▎ ", line::dim()));
                    self.block_line(vec![Span::new(lang.clone(), line::dim())], &prefix, &prefix);
                }
                self.code = Some(lang);
            }
            Tag::List(start) => {
                self.flush_paragraph();
                self.lists.push(start);
            }
            Tag::Item => {
                self.flush_paragraph();
                let depth = self.lists.len().saturating_sub(1);
                let marker = match self.lists.last_mut() {
                    Some(Some(n)) => {
                        let m = format!("{n}. ");
                        *n += 1;
                        m
                    }
                    _ => "• ".to_string(),
                };
                let indent = "  ".repeat(depth);
                let lead = self.quote_spans(indent.clone(), &marker);
                let rest = self.quote_spans(
                    "  ".repeat(depth),
                    &" ".repeat(line::width(&marker)),
                );
                self.item = Some(Item { lead, rest });
            }
            Tag::Emphasis => self.fmt.emphasis = true,
            Tag::Strong => self.fmt.strong = true,
            Tag::Strikethrough => self.fmt.strike = true,
            Tag::Link { .. } => self.fmt.link = true,
            Tag::Table(_) => {
                self.flush_paragraph();
                self.table = true;
            }
            Tag::TableHead | Tag::TableRow => {
                self.flush_paragraph();
            }
            Tag::TableCell if !self.inline.is_empty() => {
                self.inline.push(Span::new("  ", line::dim()));
            }
            _ => {}
        }
    }

    fn end(&mut self, tag: TagEnd) {
        match tag {
            TagEnd::Paragraph => self.flush_paragraph(),
            TagEnd::Heading(level) => {
                self.heading = None;
                let style = if matches!(level, HeadingLevel::H1 | HeadingLevel::H2) {
                    line::accent()
                } else {
                    line::bold()
                };
                self.inline.iter_mut().for_each(|s| s.style = s.style.patch(style));
                self.flush_paragraph();
                self.gap();
            }
            TagEnd::BlockQuote(_) => {
                self.flush_paragraph();
                self.quote = self.quote.saturating_sub(1);
                self.gap();
            }
            TagEnd::CodeBlock => {
                self.code = None;
                self.gap();
            }
            TagEnd::List(_) => {
                self.lists.pop();
                self.gap();
            }
            TagEnd::Item => {
                self.flush_item();
                self.item = None;
            }
            TagEnd::Emphasis => self.fmt.emphasis = false,
            TagEnd::Strong => self.fmt.strong = false,
            TagEnd::Strikethrough => self.fmt.strike = false,
            TagEnd::Link => self.fmt.link = false,
            TagEnd::TableHead | TagEnd::TableRow => {
                self.flush_paragraph();
            }
            TagEnd::TableCell => {
                self.inline.push(Span::new("  ", Style::default()));
            }
            TagEnd::Table => {
                self.table = false;
                self.gap();
            }
            _ => {}
        }
    }

    fn begin(&mut self) {
        self.inline.clear();
    }

    fn text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let mut style = Style::default();
        if self.fmt.strong {
            style = style.add_modifier(Modifier::BOLD);
        }
        if self.fmt.emphasis {
            style = style.add_modifier(Modifier::ITALIC);
        }
        if self.fmt.strike {
            style = style.add_modifier(Modifier::CROSSED_OUT);
        }
        if self.fmt.link {
            style = style.add_modifier(Modifier::UNDERLINED);
        }
        self.inline.push(Span::new(text, style));
    }

    fn quote_spans(&self, indent: String, marker: &str) -> Vec<Span> {
        let mut spans = Vec::new();
        for _ in 0..self.quote {
            spans.push(Span::new("│ ", line::dim()));
        }
        if !indent.is_empty() {
            spans.push(Span::new(indent, Style::default()));
        }
        if !marker.is_empty() {
            spans.push(Span::new(marker.to_string(), line::dim()));
        }
        spans
    }

    /// A paragraph of inline spans: the item's hanging indent, or the block's prefix.
    fn flush_paragraph(&mut self) {
        if self.inline.is_empty() {
            return;
        }
        let spans = std::mem::take(&mut self.inline);
        if let Some(item) = self.item.take() {
            let lines = line::wrap(&spans, self.width, &item.lead, &item.rest);
            self.out.extend(lines);
            self.item = Some(item);
        } else {
            let first = self.quote_prefix();
            let rest = self.quote_prefix();
            let lines = line::wrap(&spans, self.width, &first, &rest);
            self.out.extend(lines);
        }
    }

    fn flush_item(&mut self) {
        if !self.inline.is_empty() {
            self.flush_paragraph();
        }
    }

    fn quote_prefix(&self) -> Vec<Span> {
        let mut spans = Vec::new();
        for _ in 0..self.quote {
            spans.push(Span::new("│ ", line::dim()));
        }
        spans
    }

    fn block_line(&mut self, spans: Vec<Span>, first: &[Span], rest: &[Span]) {
        self.out.extend(line::wrap(&spans, self.width, first, rest));
    }

    fn code_lines(&mut self, text: &str) {
        let prefix = {
            let mut p = self.quote_prefix();
            p.push(Span::new("▎ ", line::dim()));
            p
        };
        let text = text.trim_end_matches('\n');
        for raw in text.split('\n') {
            let spans = [Span::new(raw.to_string(), line::dim())];
            let lines = line::wrap(&spans, self.width, &prefix, &prefix);
            self.out.extend(lines);
        }
    }

    fn gap(&mut self) {
        if self.out.last().is_some_and(|l| !l.is_empty()) {
            self.out.push(LogLine::default());
        }
    }

    fn finish(mut self) -> Vec<LogLine> {
        self.flush_paragraph();
        while self.out.last().is_some_and(|l| l.is_empty()) {
            self.out.pop();
        }
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(lines: &[LogLine]) -> Vec<String> {
        lines.iter().map(LogLine::plain).collect()
    }

    #[test]
    fn headings_lists_and_quotes() {
        let lines = render("# Title\n\n- one\n- two\n\n> quoted", 40);
        let text = plain(&lines);
        assert_eq!(text[0], "Title");
        assert!(text.iter().any(|l| l == "• one"), "{text:?}");
        assert!(text.iter().any(|l| l == "• two"), "{text:?}");
        assert!(text.iter().any(|l| l.contains("quoted")), "{text:?}");
        assert!(text.iter().any(|l| l.starts_with("│ quoted")), "{text:?}");
    }

    #[test]
    fn ordered_and_nested_lists_keep_their_markers() {
        let lines = render("1. first\n2. second\n\n- outer\n  - inner", 40);
        let text = plain(&lines);
        assert!(text.iter().any(|l| l == "1. first"), "{text:?}");
        assert!(text.iter().any(|l| l == "2. second"), "{text:?}");
        assert!(text.iter().any(|l| l == "• outer"), "{text:?}");
        assert!(text.iter().any(|l| l.starts_with("  • inner")), "{text:?}");
    }

    #[test]
    fn code_blocks_keep_lines_and_drop_fences() {
        let lines = render("before\n\n```rust\nlet x = 1;\n```\n\nafter", 40);
        let text = plain(&lines);
        assert!(text.iter().any(|l| l.contains("let x = 1;")), "{text:?}");
        assert!(!text.iter().any(|l| l.contains("```")), "{text:?}");
        assert!(text.iter().any(|l| l == "▎ rust"), "{text:?}");
    }

    #[test]
    fn inline_markup_loses_its_marks() {
        let lines = render("a **bold** and `code` and ~~gone~~", 60);
        let joined = lines.iter().map(LogLine::plain).collect::<Vec<_>>().join(" ");
        assert!(joined.contains("a bold and"), "{joined}");
        assert!(joined.contains("code"), "{joined}");
        assert!(!joined.contains("**"), "{joined}");
        assert!(!joined.contains('`'), "{joined}");
        assert!(!joined.contains("~~"), "{joined}");
    }

    #[test]
    fn long_paragraphs_wrap_to_the_width() {
        let lines = render("word ".repeat(40).trim(), 30);
        assert!(lines.iter().all(|l| l.width() <= 30), "{:?}", plain(&lines));
        assert!(lines.len() > 3);
    }
}
