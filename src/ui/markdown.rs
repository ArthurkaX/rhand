//! Markdown for the feed: headings, lists, quotes, rules, inline styles and
//! fenced code, rendered to styled lines without syntax highlighting.

use pulldown_cmark::{Alignment, CodeBlockKind, Event, HeadingLevel, Options, Parser, Tag, TagEnd};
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
        table: None,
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

/// Rows collected while a table is being parsed.
#[derive(Default)]
struct Table {
    aligns: Vec<Alignment>,
    rows: Vec<Vec<LogLine>>,
    row: Vec<LogLine>,
    /// How many of the first rows are the header.
    head: usize,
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
    table: Option<Table>,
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
            Tag::Table(aligns) => {
                self.flush_paragraph();
                self.table = Some(Table { aligns, ..Table::default() });
            }
            Tag::TableHead | Tag::TableRow => {
                if let Some(table) = &mut self.table {
                    table.row.clear();
                }
            }
            Tag::TableCell => self.begin(),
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
            TagEnd::TableCell => {
                let mut cell = LogLine::default();
                for span in std::mem::take(&mut self.inline) {
                    cell.spans.push(span);
                }
                if let Some(table) = &mut self.table {
                    table.row.push(cell);
                }
            }
            TagEnd::TableHead => {
                if let Some(table) = &mut self.table {
                    let row = std::mem::take(&mut table.row);
                    table.rows.push(row);
                    table.head = table.rows.len();
                }
            }
            TagEnd::TableRow => {
                if let Some(table) = &mut self.table {
                    let row = std::mem::take(&mut table.row);
                    if !row.is_empty() {
                        table.rows.push(row);
                    }
                }
            }
            TagEnd::Table => {
                if let Some(table) = self.table.take() {
                    let lines = table_lines(table, self.width);
                    self.out.extend(lines);
                }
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
        let mut style = line::text();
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

/// A table as a box: `┌──┬──┐`, padded and aligned cells, `├──┼──┤` under the
/// header and `└──┴──┘`. Columns shrink and cells are cut when the table does
/// not fit `width`.
fn table_lines(table: Table, width: usize) -> Vec<LogLine> {
    let cols = table.rows.iter().map(Vec::len).max().unwrap_or(0);
    if cols == 0 {
        return Vec::new();
    }
    let mut widths = vec![1usize; cols];
    for row in &table.rows {
        for (i, cell) in row.iter().enumerate() {
            widths[i] = widths[i].max(cell.width());
        }
    }
    let cap = (width / 2).max(6);
    for w in &mut widths {
        *w = (*w).min(cap);
    }
    let overhead = 3 * cols + 1;
    let avail = width.saturating_sub(overhead).max(cols);
    while widths.iter().sum::<usize>() > avail {
        let Some(widest) = widths
            .iter()
            .enumerate()
            .filter(|(_, w)| **w > 3)
            .max_by_key(|(_, w)| **w)
            .map(|(i, _)| i)
        else {
            break;
        };
        widths[widest] -= 1;
    }

    let mut lines = vec![border(&widths, '┌', '┬', '┐')];
    for (r, row) in table.rows.iter().enumerate() {
        lines.push(row_line(row, &widths, &table.aligns, r < table.head));
        if table.head > 0 && r + 1 == table.head && r + 1 < table.rows.len() {
            lines.push(border(&widths, '├', '┼', '┤'));
        }
    }
    lines.push(border(&widths, '└', '┴', '┘'));
    lines
}

fn border(widths: &[usize], left: char, middle: char, right: char) -> LogLine {
    let mut line = LogLine::new(left.to_string(), line::dim());
    for (i, width) in widths.iter().enumerate() {
        line.push("─".repeat(width + 2), line::dim());
        line.push(
            if i + 1 == widths.len() { right } else { middle }.to_string(),
            line::dim(),
        );
    }
    line
}

fn row_line(row: &[LogLine], widths: &[usize], aligns: &[Alignment], head: bool) -> LogLine {
    let mut out = LogLine::new("│", line::dim());
    for (i, width) in widths.iter().enumerate() {
        let cell = row.get(i).cloned().unwrap_or_default();
        let cell = fit(&cell, *width);
        let pad = width.saturating_sub(cell.width());
        let (before, after) = match aligns.get(i) {
            Some(Alignment::Right) => (pad, 0),
            Some(Alignment::Center) => (pad / 2, pad - pad / 2),
            _ => (0, pad),
        };
        out.push(" ", Style::default());
        out.push(" ".repeat(before), Style::default());
        for span in cell.spans {
            let style = if head { span.style.add_modifier(Modifier::BOLD) } else { span.style };
            out.push(span.text, style);
        }
        out.push(" ".repeat(after), Style::default());
        out.push(" ", Style::default());
        out.push("│", line::dim());
    }
    out
}

fn fit(cell: &LogLine, width: usize) -> LogLine {
    if cell.width() <= width {
        return cell.clone();
    }
    let mut out = LogLine::default();
    let mut col = 0usize;
    let keep = width.saturating_sub(1);
    'outer: for span in &cell.spans {
        let mut run = String::new();
        for ch in span.text.chars() {
            let w = unicode_width::UnicodeWidthChar::width(ch).unwrap_or(0);
            if col + w > keep {
                out.push(run, span.style);
                break 'outer;
            }
            col += w;
            run.push(ch);
        }
        out.push(run, span.style);
    }
    out.push("…", line::dim());
    out
}

/// A reasoning step's title: the bold lead (`**Clarifying the task**`) or,
/// failing that, its first line. Past tense once the step is done.
pub fn thinking_title(text: &str) -> Option<String> {
    let trimmed = text.trim_start();
    if let Some(rest) = trimmed.strip_prefix("**")
        && let Some(end) = rest.find("**")
    {
        let title = clean_title(&rest[..end], 100);
        if !title.is_empty() {
            return Some(past_tense(&title));
        }
    }
    let first = text.lines().map(str::trim).find(|line| !line.is_empty())?;
    let title = clean_title(first, 100);
    (!title.is_empty()).then(|| past_tense(&title))
}

fn clean_title(text: &str, limit: usize) -> String {
    let plain: String = text
        .chars()
        .filter(|c| !matches!(c, '*' | '#' | '`' | '_'))
        .collect();
    let words = plain.split_whitespace().collect::<Vec<_>>().join(" ");
    if words.chars().count() > limit {
        let mut cut: String = words.chars().take(limit).collect();
        cut.push('…');
        cut
    } else {
        words
    }
}

const NOT_VERBS: [&str; 12] = [
    "anything", "billing", "ceiling", "evening", "everything", "morning", "nothing", "pricing",
    "something", "spring", "string", "things",
];

/// "Clarifying the task" -> "Clarified the task": only a leading -ing word
/// changes (and one joined by "and" or "or"); anything else stays as it is.
pub fn past_tense(title: &str) -> String {
    let mut words: Vec<String> = title.split(' ').map(str::to_string).collect();
    let Some(first) = words.first().and_then(|w| past(w)) else {
        return title.to_string();
    };
    words[0] = first;
    let mut i = 1;
    while i + 1 < words.len() {
        if (words[i] == "and" || words[i] == "or")
            && let Some(done) = past(&words[i + 1])
        {
            words[i + 1] = done;
        }
        i += 1;
    }
    words.join(" ")
}

fn past(word: &str) -> Option<String> {
    let low = word.to_lowercase();
    if !low.ends_with("ing") || low.len() < 5 || !low.chars().all(char::is_alphabetic) {
        return None;
    }
    if NOT_VERBS.contains(&low.as_str()) {
        return None;
    }
    let irregular = [
        ("being", "was"), ("beginning", "began"), ("breaking", "broke"), ("bringing", "brought"),
        ("building", "built"), ("buying", "bought"), ("catching", "caught"), ("choosing", "chose"),
        ("coming", "came"), ("cutting", "cut"), ("dealing", "dealt"), ("digging", "dug"),
        ("doing", "did"), ("drawing", "drew"), ("feeling", "felt"), ("finding", "found"),
        ("getting", "got"), ("giving", "gave"), ("going", "went"), ("having", "had"),
        ("hitting", "hit"), ("holding", "held"), ("keeping", "kept"), ("knowing", "knew"),
        ("laying", "laid"), ("leading", "led"), ("leaving", "left"), ("letting", "let"),
        ("losing", "lost"), ("making", "made"), ("meaning", "meant"), ("meeting", "met"),
        ("paying", "paid"), ("putting", "put"), ("reading", "read"), ("running", "ran"),
        ("saying", "said"), ("seeing", "saw"), ("seeking", "sought"), ("selling", "sold"),
        ("sending", "sent"), ("setting", "set"), ("shooting", "shot"), ("showing", "showed"),
        ("sitting", "sat"), ("speaking", "spoke"), ("spending", "spent"), ("splitting", "split"),
        ("standing", "stood"), ("sticking", "stuck"), ("taking", "took"), ("teaching", "taught"),
        ("telling", "told"), ("thinking", "thought"), ("understanding", "understood"),
        ("winning", "won"), ("writing", "wrote"),
    ];
    let done = if let Some((_, done)) = irregular.iter().find(|(ing, _)| *ing == low) {
        (*done).to_string()
    } else {
        let stem = &low[..low.len() - 3];
        if stem.ends_with('y') && !stem[stem.len() - 2..].starts_with(['a', 'e', 'i', 'o', 'u']) {
            format!("{}ied", &stem[..stem.len() - 1])
        } else if stem.ends_with('e') {
            format!("{stem}d")
        } else {
            format!("{stem}ed")
        }
    };
    let mut chars = done.chars();
    let mut out = chars.next().map(|c| c.to_string()).unwrap_or_default();
    if word.chars().next().is_some_and(char::is_uppercase) {
        out = out.to_uppercase();
    }
    out.push_str(chars.as_str());
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(lines: &[LogLine]) -> Vec<String> {
        lines.iter().map(LogLine::plain).collect()
    }

    #[test]
    fn thinking_titles_are_past_tense() {
        assert_eq!(thinking_title("**Clarifying the task**\n\nThe request is vague.").as_deref(), Some("Clarified the task"));
        assert_eq!(thinking_title("**Running the tests**").as_deref(), Some("Ran the tests"));
        assert_eq!(thinking_title("Checking and fixing").as_deref(), Some("Checked and fixed"));
        assert_eq!(thinking_title("\n\n  ").as_deref(), None);
        assert_eq!(thinking_title("Reading the file").as_deref(), Some("Read the file"));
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
    fn tables_are_drawn_as_aligned_columns() {
        let md = "| name | id |\n|:-----|----:|\n| alpha | 7 |\n| b | 42 |\n";
        let lines = render(md, 40);
        let text = plain(&lines);
        assert!(text[0].starts_with('┌'), "{text:?}");
        assert!(text.last().unwrap().starts_with('└'), "{text:?}");
        assert!(text.iter().any(|l| l.contains("name") && l.contains('│') && l.contains("id")), "{text:?}");
        assert!(text.iter().any(|l| l.starts_with('├') && l.contains('┼')), "{text:?}");
        let width = lines[0].width();
        assert!(width <= 40, "{width}");
        assert!(lines.iter().all(|l| l.width() == width), "{text:?}");
        // `id` is right aligned: its values end at the same column.
        let rows: Vec<&String> = text.iter().filter(|l| l.contains('│')).collect();
        let ends: Vec<usize> = rows.iter().map(|l| l.rfind('│').unwrap()).collect();
        assert!(ends.windows(2).all(|w| w[0] == w[1]), "{text:?}");
    }

    #[test]
    fn wide_tables_shrink_and_cut_cells() {
        let md = "| aaaaaaaaaa | bbbbbbbbbb |\n|---|---|\n| cccccccccc | dddddddddd |\n";
        let lines = render(md, 24);
        let text = plain(&lines);
        assert!(lines.iter().all(|l| l.width() <= 24), "{text:?}");
        assert!(text.iter().any(|l| l.contains('…')), "{text:?}");
        let width = lines[0].width();
        assert!(lines.iter().all(|l| l.width() == width), "{text:?}");
    }

    #[test]
    fn long_paragraphs_wrap_to_the_width() {
        let lines = render("word ".repeat(40).trim(), 30);
        assert!(lines.iter().all(|l| l.width() <= 30), "{:?}", plain(&lines));
        assert!(lines.len() > 3);
    }
}
