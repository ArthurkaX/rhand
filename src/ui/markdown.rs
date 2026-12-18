//! Markdown for the feed: headings, lists, quotes, rules, links, tables and
//! fenced code with a small, palette-coloured highlighter.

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
        lasts: Vec::new(),
        at: 0,
        item: None,
        heading: None,
        code: None,
        links: Vec::new(),
        table: None,
    };
    let mut options = Options::empty();
    options.insert(Options::ENABLE_STRIKETHROUGH);
    options.insert(Options::ENABLE_TASKLISTS);
    options.insert(Options::ENABLE_TABLES);
    let events: Vec<Event<'_>> = Parser::new_ext(text, options).collect();
    let lasts = list_lasts(&events);
    r.lasts = lasts;
    for (at, event) in events.into_iter().enumerate() {
        r.at = at;
        r.event(event);
    }
    r.finish()
}

/// The last number of every ordered list, keyed by the index of its start event.
fn list_lasts(events: &[Event<'_>]) -> Vec<Option<u64>> {
    let mut lasts = vec![None; events.len()];
    let mut open: Vec<(usize, u64, u64)> = Vec::new();
    for (at, event) in events.iter().enumerate() {
        match event {
            Event::Start(Tag::List(start)) => open.push((at, start.unwrap_or(1), 0)),
            Event::Start(Tag::Item) => {
                if let Some((_, _, count)) = open.last_mut() {
                    *count += 1;
                }
            }
            Event::End(TagEnd::List(_)) => {
                if let Some((index, start, count)) = open.pop() {
                    lasts[index] = Some(start + count.saturating_sub(1));
                }
            }
            _ => {}
        }
    }
    lasts
}

#[derive(Clone, Copy, Default)]
struct Fmt {
    strong: bool,
    emphasis: bool,
    strike: bool,
    link: bool,
}

/// An ordered list: the next number and the number its marker width is taken from.
struct ListState {
    next: u64,
    last: u64,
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
    lists: Vec<Option<ListState>>,
    /// The last number of every ordered list, by the start event's index.
    lasts: Vec<Option<u64>>,
    at: usize,
    item: Option<Item>,
    heading: Option<HeadingLevel>,
    /// Language of the open fenced code block (empty when there is none).
    code: Option<String>,
    /// Destinations of the open links, for ` (url)` after their text.
    links: Vec<String>,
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
            Event::Code(text) => self.inline.push(Span::new(text.to_string(), line::code())),
            Event::InlineMath(text) | Event::DisplayMath(text) => {
                self.inline
                    .push(Span::new(format!(" ${text}$ "), line::code()));
            }
            Event::SoftBreak => self.inline.push(Span::new(" ", Style::default())),
            Event::HardBreak => self.inline.push(Span::new("\n", Style::default())),
            Event::Rule => {
                self.flush_paragraph();
                self.block_line(vec![Span::new("---", line::rule())], &[], &[]);
                self.gap();
            }
            Event::TaskListMarker(done) => {
                self.inline
                    .push(Span::new(if done { "☑ " } else { "☐ " }, line::dim()));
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
                self.gap();
                self.code = Some(lang.trim().to_string());
            }
            Tag::List(start) => {
                self.flush_paragraph();
                let last = self
                    .lasts
                    .get(self.at)
                    .copied()
                    .flatten()
                    .unwrap_or(start.unwrap_or(1));
                self.lists.push(start.map(|next| ListState { next, last }));
            }
            Tag::Item => {
                self.flush_paragraph();
                let depth = self.lists.len().saturating_sub(1);
                let marker = match self.lists.last_mut() {
                    Some(Some(list)) => {
                        let number = list.next;
                        list.next += 1;
                        let width = list.last.to_string().len() + 2;
                        format!("{:<width$}", format!("{number}."))
                    }
                    _ => "- ".to_string(),
                };
                let indent = "  ".repeat(depth);
                let lead = self.quote_spans(indent.clone(), &marker);
                let rest = self.quote_spans("  ".repeat(depth), &" ".repeat(line::width(&marker)));
                self.item = Some(Item { lead, rest });
            }
            Tag::Emphasis => self.fmt.emphasis = true,
            Tag::Strong => self.fmt.strong = true,
            Tag::Strikethrough => self.fmt.strike = true,
            Tag::Link { dest_url, .. } => {
                self.links.push(dest_url.to_string());
                self.fmt.link = true;
            }
            Tag::Table(aligns) => {
                self.flush_paragraph();
                self.table = Some(Table {
                    aligns,
                    ..Table::default()
                });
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
                let mut style = line::bold();
                if level == HeadingLevel::H1 {
                    style = style.add_modifier(Modifier::ITALIC | Modifier::UNDERLINED);
                }
                self.inline
                    .iter_mut()
                    .for_each(|s| s.style = s.style.patch(style));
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
            TagEnd::Link => {
                self.fmt.link = false;
                if let Some(url) = self.links.pop() {
                    self.inline
                        .push(Span::new(format!(" ({url})"), line::dim()));
                }
            }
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
        let mut style = if self.quote > 0 {
            line::italic_dim()
        } else {
            line::text()
        };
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
            style = style
                .fg(line::accent_color())
                .add_modifier(Modifier::UNDERLINED);
        }
        self.inline.push(Span::new(text, style));
    }

    fn quote_spans(&self, indent: String, marker: &str) -> Vec<Span> {
        let mut spans = Vec::new();
        for _ in 0..self.quote {
            spans.push(Span::new("▌ ", line::dim()));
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
            spans.push(Span::new("▌ ", line::dim()));
        }
        spans
    }

    fn block_line(&mut self, spans: Vec<Span>, first: &[Span], rest: &[Span]) {
        self.out.extend(line::wrap(&spans, self.width, first, rest));
    }

    fn code_lines(&mut self, text: &str) {
        let lang = self.code.clone().unwrap_or_default();
        let prefix = [Span::new("  ", Style::default())];
        let text = text.trim_end_matches('\n');
        for raw in text.split('\n') {
            let spans = highlight(raw, &lang);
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

fn comment_marker(lang: &str) -> Option<&'static str> {
    match lang {
        "rust" | "rs" | "c" | "cpp" | "c++" | "h" | "js" | "javascript" | "ts" | "typescript"
        | "go" | "java" | "swift" | "kotlin" | "scala" | "cs" | "csharp" => Some("//"),
        "python" | "py" | "sh" | "bash" | "shell" | "zsh" | "toml" | "yaml" | "yml" | "ruby"
        | "rb" | "makefile" | "dockerfile" => Some("#"),
        "sql" | "lua" | "haskell" | "hs" => Some("--"),
        _ => None,
    }
}

fn keywords(lang: &str) -> &'static [&'static str] {
    match lang {
        "rust" | "rs" => &[
            "fn",
            "let",
            "mut",
            "pub",
            "struct",
            "enum",
            "impl",
            "trait",
            "for",
            "while",
            "if",
            "else",
            "match",
            "return",
            "use",
            "mod",
            "const",
            "static",
            "async",
            "await",
            "move",
            "where",
            "Self",
            "self",
            "crate",
            "super",
            "in",
            "as",
            "loop",
            "break",
            "continue",
            "true",
            "false",
            "Some",
            "None",
            "Ok",
            "Err",
            "type",
            "ref",
            "dyn",
            "unsafe",
            "extern",
            "macro_rules",
        ],
        "python" | "py" => &[
            "def", "class", "import", "from", "lambda", "with", "try", "except", "finally", "pass",
            "and", "or", "not", "is", "elif", "raise", "yield", "return", "if", "else", "for",
            "while", "in", "as", "True", "False", "None", "async", "await", "global", "nonlocal",
            "assert", "del",
        ],
        "js" | "javascript" | "ts" | "typescript" => &[
            "function",
            "const",
            "let",
            "var",
            "new",
            "this",
            "typeof",
            "instanceof",
            "return",
            "if",
            "else",
            "for",
            "while",
            "do",
            "switch",
            "case",
            "break",
            "continue",
            "class",
            "extends",
            "import",
            "export",
            "from",
            "async",
            "await",
            "try",
            "catch",
            "finally",
            "throw",
            "true",
            "false",
            "null",
            "undefined",
            "interface",
            "type",
            "enum",
            "public",
            "private",
            "readonly",
        ],
        "sh" | "bash" | "shell" | "zsh" => &[
            "if", "then", "else", "elif", "fi", "for", "while", "do", "done", "case", "esac",
            "function", "export", "local", "return", "in", "echo", "cd", "set", "unset", "read",
            "printf",
        ],
        "go" => &[
            "func",
            "package",
            "import",
            "var",
            "const",
            "type",
            "struct",
            "interface",
            "for",
            "if",
            "else",
            "switch",
            "case",
            "return",
            "go",
            "defer",
            "select",
            "chan",
            "map",
            "range",
            "break",
            "continue",
            "true",
            "false",
            "nil",
        ],
        _ => &[],
    }
}

/// A code line in the palette's few colours: comments, strings, numbers and
/// keywords; everything else is the code colour.
fn highlight(line: &str, lang: &str) -> Vec<Span> {
    let marker = comment_marker(lang);
    let chars: Vec<char> = line.chars().collect();
    if let Some(marker) = marker
        && line.trim_start().starts_with(marker)
    {
        return vec![Span::new(line.to_string(), line::italic_dim())];
    }
    let words = keywords(lang);
    let mut spans = Vec::new();
    let mut plain = String::new();
    let mut i = 0;
    while i < chars.len() {
        let rest: String = chars[i..].iter().collect();
        if let Some(marker) = marker
            && rest.starts_with(marker)
            && (marker != "#" || i == 0 || chars[i - 1].is_whitespace())
        {
            if !plain.is_empty() {
                spans.push(Span::new(std::mem::take(&mut plain), line::code()));
            }
            spans.push(Span::new(rest, line::italic_dim()));
            return spans;
        }
        let ch = chars[i];
        if ch == '"' || ch == '\'' {
            if !plain.is_empty() {
                spans.push(Span::new(std::mem::take(&mut plain), line::code()));
            }
            let quote = ch;
            let mut text = String::new();
            text.push(ch);
            i += 1;
            while i < chars.len() {
                let c = chars[i];
                text.push(c);
                i += 1;
                if c == '\\' && i < chars.len() {
                    text.push(chars[i]);
                    i += 1;
                } else if c == quote {
                    break;
                }
            }
            spans.push(Span::new(text, line::string()));
            continue;
        }
        if ch.is_ascii_digit() {
            if !plain.is_empty() {
                spans.push(Span::new(std::mem::take(&mut plain), line::code()));
            }
            let mut text = String::new();
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || chars[i] == '.' || chars[i] == '_')
            {
                text.push(chars[i]);
                i += 1;
            }
            spans.push(Span::new(text, line::number()));
            continue;
        }
        if ch.is_alphanumeric() || ch == '_' {
            if !plain.is_empty() {
                spans.push(Span::new(std::mem::take(&mut plain), line::code()));
            }
            let mut text = String::new();
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                text.push(chars[i]);
                i += 1;
            }
            let style = if words.contains(&text.as_str()) {
                line::accent_plain()
            } else {
                line::code()
            };
            spans.push(Span::new(text, style));
            continue;
        }
        plain.push(ch);
        i += 1;
    }
    if !plain.is_empty() {
        spans.push(Span::new(plain, line::code()));
    }
    spans
}

/// Renders text that is still streaming: complete blocks as Markdown, the tail
/// as plain text, so an open fence never flashes half-parsed.
pub fn render_streaming(text: &str, width: usize, done: bool) -> Vec<LogLine> {
    if done {
        return render(text, width);
    }
    let cut = stable_boundary(text);
    let (stable, rest) = text.split_at(cut);
    let mut lines = render(stable, width);
    if !rest.trim().is_empty() {
        let spans = [Span::new(rest.to_string(), line::text())];
        lines.extend(line::wrap(&spans, width, &[], &[]));
    }
    lines
}

/// The length of the text up to the last complete block: a blank line outside a
/// fence, or the line before an open fence.
fn stable_boundary(text: &str) -> usize {
    let mut fence = false;
    let mut fence_start = 0;
    let mut last = 0;
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        let is_fence = line.trim_start().starts_with("```");
        if is_fence {
            if fence {
                fence = false;
            } else {
                fence = true;
                fence_start = offset;
            }
        }
        offset += line.len();
        if !fence && (is_fence || line.trim().is_empty()) {
            last = offset;
        }
    }
    if fence { fence_start } else { last }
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
        if r + 1 < table.rows.len() {
            lines.push(border(&widths, '├', '┼', '┤'));
        }
    }
    lines.push(border(&widths, '└', '┴', '┘'));
    lines
}

fn border(widths: &[usize], left: char, middle: char, right: char) -> LogLine {
    let mut line = LogLine::new(left.to_string(), line::rule());
    for (i, width) in widths.iter().enumerate() {
        line.push("─".repeat(width + 2), line::rule());
        line.push(
            if i + 1 == widths.len() { right } else { middle }.to_string(),
            line::rule(),
        );
    }
    line
}

fn row_line(row: &[LogLine], widths: &[usize], aligns: &[Alignment], head: bool) -> LogLine {
    let mut out = LogLine::new("│", line::rule());
    for (i, width) in widths.iter().enumerate() {
        let cell = row.get(i).cloned().unwrap_or_default();
        let cell = fit(&cell, *width);
        let pad = width.saturating_sub(cell.width());
        let align = if head {
            Some(Alignment::Center)
        } else {
            aligns.get(i).copied()
        };
        let (before, after) = match align {
            Some(Alignment::Right) => (pad, 0),
            Some(Alignment::Center) => (pad / 2, pad - pad / 2),
            _ => (0, pad),
        };
        out.push(" ", Style::default());
        out.push(" ".repeat(before), Style::default());
        for span in cell.spans {
            let style = if head {
                span.style.add_modifier(Modifier::BOLD)
            } else {
                span.style
            };
            out.push(span.text, style);
        }
        out.push(" ".repeat(after), Style::default());
        out.push(" ", Style::default());
        out.push("│", line::rule());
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

/// A reasoning step's title (the bold lead `**Clarifying the task**`, or its
/// first line) and the body under it, for `/thinking full`.
pub fn thinking_parts(text: &str) -> (Option<String>, String) {
    let trimmed = text.trim_start();
    if let Some(rest) = trimmed.strip_prefix("**")
        && let Some(end) = rest.find("**")
    {
        let title = clean_title(&rest[..end], 100);
        if !title.is_empty() {
            return (Some(past_tense(&title)), rest[end + 2..].trim().to_string());
        }
    }
    let mut lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
    let Some(first) = lines.next() else {
        return (None, String::new());
    };
    let title = clean_title(first, 100);
    let body = lines.collect::<Vec<_>>().join("\n");
    (
        if title.is_empty() {
            None
        } else {
            Some(past_tense(&title))
        },
        body,
    )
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
    "anything",
    "billing",
    "ceiling",
    "evening",
    "everything",
    "morning",
    "nothing",
    "pricing",
    "something",
    "spring",
    "string",
    "things",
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
        ("being", "was"),
        ("beginning", "began"),
        ("breaking", "broke"),
        ("bringing", "brought"),
        ("building", "built"),
        ("buying", "bought"),
        ("catching", "caught"),
        ("choosing", "chose"),
        ("coming", "came"),
        ("cutting", "cut"),
        ("dealing", "dealt"),
        ("digging", "dug"),
        ("doing", "did"),
        ("drawing", "drew"),
        ("feeling", "felt"),
        ("finding", "found"),
        ("getting", "got"),
        ("giving", "gave"),
        ("going", "went"),
        ("having", "had"),
        ("hitting", "hit"),
        ("holding", "held"),
        ("keeping", "kept"),
        ("knowing", "knew"),
        ("laying", "laid"),
        ("leading", "led"),
        ("leaving", "left"),
        ("letting", "let"),
        ("losing", "lost"),
        ("making", "made"),
        ("meaning", "meant"),
        ("meeting", "met"),
        ("paying", "paid"),
        ("putting", "put"),
        ("reading", "read"),
        ("running", "ran"),
        ("saying", "said"),
        ("seeing", "saw"),
        ("seeking", "sought"),
        ("selling", "sold"),
        ("sending", "sent"),
        ("setting", "set"),
        ("shooting", "shot"),
        ("showing", "showed"),
        ("sitting", "sat"),
        ("speaking", "spoke"),
        ("spending", "spent"),
        ("splitting", "split"),
        ("standing", "stood"),
        ("sticking", "stuck"),
        ("taking", "took"),
        ("teaching", "taught"),
        ("telling", "told"),
        ("thinking", "thought"),
        ("understanding", "understood"),
        ("winning", "won"),
        ("writing", "wrote"),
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
    fn numbered_lists_line_up_their_numbers() {
        let text = plain(&render("8. eight\n9. nine\n10. ten\n11. eleven", 40));
        assert_eq!(text, ["8.  eight", "9.  nine", "10. ten", "11. eleven"]);
        let nested = plain(&render("1. one\n   1. inner", 40));
        assert_eq!(nested, ["1. one", "  1. inner"]);
    }

    #[test]
    fn thinking_parts_split_the_title_from_the_body() {
        let (title, body) = thinking_parts("**Checking the flag**\n\nThe flag is in clap.");
        assert_eq!(title.as_deref(), Some("Checked the flag"));
        assert_eq!(body, "The flag is in clap.");
        let (title, body) = thinking_parts("Reading the code\nmore detail");
        assert_eq!(title.as_deref(), Some("Read the code"));
        assert_eq!(body, "more detail");
    }

    #[test]
    fn thinking_titles_are_past_tense() {
        assert_eq!(
            thinking_parts("**Clarifying the task**\n\nThe request is vague.")
                .0
                .as_deref(),
            Some("Clarified the task")
        );
        assert_eq!(
            thinking_parts("**Running the tests**").0.as_deref(),
            Some("Ran the tests")
        );
        assert_eq!(
            thinking_parts("Checking and fixing").0.as_deref(),
            Some("Checked and fixed")
        );
        assert_eq!(thinking_parts("\n\n  ").0, None);
        assert_eq!(
            thinking_parts("Reading the file").0.as_deref(),
            Some("Read the file")
        );
    }

    #[test]
    fn headings_lists_and_quotes() {
        let lines = render("# Title\n\n- one\n- two\n\n> quoted", 40);
        let text = plain(&lines);
        assert_eq!(text[0], "Title");
        assert!(text.iter().any(|l| l == "- one"), "{text:?}");
        assert!(text.iter().any(|l| l == "- two"), "{text:?}");
        assert!(text.iter().any(|l| l.contains("quoted")), "{text:?}");
        assert!(text.iter().any(|l| l.starts_with("▌ quoted")), "{text:?}");
    }

    #[test]
    fn ordered_numbers_align_to_the_last_one() {
        let text = (1..=10)
            .map(|n| format!("{n}. item"))
            .collect::<Vec<_>>()
            .join("\n");
        let lines = render(&text, 40);
        let shown = plain(&lines);
        assert_eq!(shown[0], "1.  item");
        assert_eq!(shown[9], "10. item");
        let second = (1..=2)
            .map(|n| format!("{n}. next"))
            .collect::<Vec<_>>()
            .join("\n");
        let lines = render(&format!("{text}\n\nbetween\n\n{second}"), 40);
        let shown = plain(&lines);
        let first = shown.iter().find(|l| l.contains("item")).unwrap();
        assert_eq!(first, "1.  item");
        let next = shown.iter().find(|l| l.contains("next")).unwrap();
        assert_eq!(next, "1. next");
    }

    #[test]
    fn ordered_and_nested_lists_keep_their_markers() {
        let lines = render("1. first\n2. second\n\n- outer\n  - inner", 40);
        let text = plain(&lines);
        assert!(text.iter().any(|l| l == "1. first"), "{text:?}");
        assert!(text.iter().any(|l| l == "2. second"), "{text:?}");
        assert!(text.iter().any(|l| l == "- outer"), "{text:?}");
        assert!(text.iter().any(|l| l.starts_with("  - inner")), "{text:?}");
    }

    #[test]
    fn code_blocks_keep_lines_and_drop_fences() {
        let lines = render("before\n\n```rust\nlet x = 1;\n```\n\nafter", 40);
        let text = plain(&lines);
        assert!(text.iter().any(|l| l.contains("let x = 1;")), "{text:?}");
        assert!(!text.iter().any(|l| l.contains("```")), "{text:?}");
        assert!(!text.iter().any(|l| l.trim() == "rust"), "{text:?}");
    }

    #[test]
    fn code_is_highlighted_in_palette_colours() {
        let lines = render("```rust\nlet x = 42; // answer\nlet s = \"hi\";\n```", 40);
        let spans: Vec<&Span> = lines.iter().flat_map(|l| &l.spans).collect();
        let style_of = |text: &str| {
            spans
                .iter()
                .find(|s| s.text.trim() == text)
                .map(|s| s.style)
                .unwrap_or_default()
        };
        assert_eq!(style_of("let"), line::accent_plain());
        assert_eq!(style_of("42"), line::number());
        assert_eq!(style_of("// answer"), line::italic_dim());
        assert_eq!(style_of("\"hi\""), line::string());
    }

    #[test]
    fn links_keep_their_url() {
        let text = plain(&render("see [the docs](https://example.com/x)", 60));
        assert!(
            text.iter().any(|l| l.contains("(https://example.com/x)")),
            "{text:?}"
        );
    }

    #[test]
    fn tables_separate_every_row() {
        let lines = render("| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |", 40);
        let text = plain(&lines);
        let separators = text.iter().filter(|l| l.starts_with("├")).count();
        assert_eq!(separators, 2, "{text:?}");
        assert!(text[1].contains("│ a │ b │"), "{text:?}");
    }

    #[test]
    fn streaming_keeps_an_open_fence_plain() {
        let lines = render_streaming("done.\n\n```rust\nlet x = 1;", 40, false);
        let text = plain(&lines);
        assert!(text.iter().any(|l| l.contains("done.")), "{text:?}");
        assert!(text.iter().any(|l| l.contains("```rust")), "{text:?}");
        let done = plain(&render_streaming("```rust\nlet x = 1;\n```", 40, true));
        assert!(!done.iter().any(|l| l.contains("```")), "{done:?}");
        assert!(done.iter().any(|l| l.contains("let x = 1;")), "{done:?}");
    }

    #[test]
    fn inline_markup_loses_its_marks() {
        let lines = render("a **bold** and `code` and ~~gone~~", 60);
        let joined = lines
            .iter()
            .map(LogLine::plain)
            .collect::<Vec<_>>()
            .join(" ");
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
        assert!(
            text.iter()
                .any(|l| l.contains("name") && l.contains('│') && l.contains("id")),
            "{text:?}"
        );
        assert!(
            text.iter().any(|l| l.starts_with('├') && l.contains('┼')),
            "{text:?}"
        );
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
