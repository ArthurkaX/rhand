//! Minimal SSE parser: bytes in, events out. Handles split chunks and CRLF.

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Event {
    pub event: String,
    pub data: String,
}

#[derive(Debug, Default)]
pub struct SseParser {
    buf: Vec<u8>,
    event: String,
    data: Vec<String>,
}

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds a chunk of bytes and returns every event completed by it.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<Event> {
        self.buf.extend_from_slice(bytes);
        let mut events = Vec::new();
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let mut line: Vec<u8> = self.buf.drain(..=pos).collect();
            line.pop();
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            let line = String::from_utf8_lossy(&line).into_owned();
            self.line(&line, &mut events);
        }
        events
    }

    /// Flushes a trailing event that was not terminated by a blank line.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        if !self.buf.is_empty() {
            let line = String::from_utf8_lossy(&std::mem::take(&mut self.buf)).into_owned();
            self.line(&line, &mut events);
        }
        if !self.data.is_empty() {
            let event = Event {
                event: std::mem::take(&mut self.event),
                data: self.take_data(),
            };
            events.push(event);
        }
        events
    }

    fn take_data(&mut self) -> String {
        let data = std::mem::take(&mut self.data);
        data.join("\n")
    }

    fn line(&mut self, line: &str, events: &mut Vec<Event>) {
        if line.is_empty() {
            if !self.data.is_empty() {
                events.push(Event {
                    event: std::mem::take(&mut self.event),
                    data: self.take_data(),
                });
            } else {
                self.event.clear();
            }
            return;
        }
        if let Some(rest) = line.strip_prefix(':') {
            let _ = rest;
            return;
        }
        let (field, value) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };
        match field {
            "event" => self.event = value.to_string(),
            "data" => self.data.push(value.to_string()),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_two_events_across_chunks() {
        let mut p = SseParser::new();
        let mut ev = p.push(b"event: ping\ndata: {\"a\":1}\n\n");
        ev.extend(p.push(b"event: message_stop\nda"));
        ev.extend(p.push(b"ta: {}\n\n"));
        assert_eq!(
            ev,
            vec![
                Event {
                    event: "ping".into(),
                    data: "{\"a\":1}".into()
                },
                Event {
                    event: "message_stop".into(),
                    data: "{}".into()
                },
            ]
        );
    }

    #[test]
    fn multi_line_data_and_crlf() {
        let mut p = SseParser::new();
        let ev = p.push(b"event: e\r\ndata: a\r\ndata: b\r\n\r\n");
        assert_eq!(
            ev,
            vec![Event {
                event: "e".into(),
                data: "a\nb".into()
            }]
        );
    }

    #[test]
    fn ignores_comments_and_flush_tail() {
        let mut p = SseParser::new();
        assert!(p.push(b": keepalive\n").is_empty());
        let ev = p.finish();
        assert!(ev.is_empty());
        let mut p = SseParser::new();
        p.push(b"event: x\ndata: tail");
        assert_eq!(
            p.finish(),
            vec![Event {
                event: "x".into(),
                data: "tail".into()
            }]
        );
    }

    #[test]
    fn event_without_data_is_dropped() {
        let mut p = SseParser::new();
        assert!(p.push(b"event: empty\n\n").is_empty());
    }
}
