//! Image decoding, thumbnails and the enlarged viewer, with native Kitty
//! graphics when the terminal exposes them and coloured half-block cells
//! everywhere else.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{Cursor, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Color, Style};
use ratatui::text::{Line as TextLine, Span as TextSpan};
use ratatui::widgets::{Clear, Paragraph};

use crate::ui::line::{self, Span};
use crate::ui::theme;

pub(super) const THUMB_COLS: u16 = 6;
pub(super) const THUMB_ROWS: u16 = 3;
pub(super) const THUMB_GAP: u16 = 1;
const THUMB_PIXELS: u32 = 6;
const MAX_BYTES: usize = 12 * 1024 * 1024;
const MAX_ENCODED: usize = MAX_BYTES.div_ceil(3) * 4;
const MAX_DIM: u32 = 8192;
const MAX_PIXELS: u64 = 9_000_000;
const MAX_ALLOC: u64 = 128 * 1024 * 1024;
const DECODED_ENTRIES: usize = 4;
const SENT_ENTRIES: usize = 64;
const DECODED_BUDGET: usize = 64 * 1024 * 1024;
const ZOOM_MIN: f64 = 1.0;
const ZOOM_MAX: f64 = 8.0;
const ZOOM_STEP: f64 = 1.25;

fn rgb(pixel: [u8; 3]) -> Color {
    Color::Rgb(pixel[0], pixel[1], pixel[2])
}

fn pad_pixel() -> [u8; 3] {
    match theme::current().band {
        Color::Rgb(r, g, b) => [r, g, b],
        _ => [0x26, 0x26, 0x2b],
    }
}

fn composite(pixel: [u8; 4], background: [u8; 3]) -> [u8; 3] {
    let alpha = u32::from(pixel[3]);
    let mix = |channel: u8, back: u8| {
        ((u32::from(channel) * alpha + u32::from(back) * (255 - alpha)) / 255) as u8
    };
    [
        mix(pixel[0], background[0]),
        mix(pixel[1], background[1]),
        mix(pixel[2], background[2]),
    ]
}

#[derive(Clone, Debug)]
pub(super) struct Thumb {
    cells: Vec<([u8; 3], [u8; 3])>,
}

impl Thumb {
    fn spans(&self, row: usize) -> Vec<Span> {
        (0..THUMB_COLS as usize)
            .filter_map(|col| {
                let (top, bottom) = *self.cells.get(row * THUMB_COLS as usize + col)?;
                Some(Span::new("▀", Style::new().fg(rgb(top)).bg(rgb(bottom))))
            })
            .collect()
    }
}

fn placeholder_row(row: usize) -> Vec<Span> {
    const ROWS: [&str; 3] = [" ┌──┐ ", " │??│ ", " └──┘ "];
    vec![Span::new(ROWS[row.min(ROWS.len() - 1)], line::warn())]
}

/// One row of a 6x3 half-block thumbnail; broken images get a small marker.
pub(super) fn thumb_row(image: &ImageRef, row: usize) -> Vec<Span> {
    match image.thumbnail() {
        Ok(thumb) => thumb.spans(row),
        Err(_) => placeholder_row(row),
    }
}

fn hash_bytes(media_type: &str, bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in media_type
        .bytes()
        .chain([0xff])
        .chain(bytes.iter().copied())
    {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x1000_0000_01b3);
    }
    hash
}

struct ImageInner {
    key: u64,
    media_type: String,
    bytes: Vec<u8>,
    error: Option<String>,
    thumb: OnceLock<Result<Thumb, String>>,
}

#[derive(Clone)]
pub(crate) struct ImageRef(Arc<ImageInner>);

impl std::fmt::Debug for ImageRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImageRef")
            .field("key", &self.0.key)
            .field("media_type", &self.0.media_type)
            .finish()
    }
}

impl PartialEq for ImageRef {
    fn eq(&self, other: &Self) -> bool {
        self.0.key == other.0.key
    }
}

impl Eq for ImageRef {}

impl ImageRef {
    pub(super) fn from_bytes(media_type: String, bytes: Vec<u8>) -> Self {
        let key = hash_bytes(&media_type, &bytes);
        if bytes.len() > MAX_BYTES {
            return Self::broken(
                key,
                media_type,
                format!(
                    "image is too large ({} MiB limit)",
                    MAX_BYTES / (1024 * 1024)
                ),
            );
        }
        Self(Arc::new(ImageInner {
            key,
            media_type,
            bytes,
            error: None,
            thumb: OnceLock::new(),
        }))
    }

    pub(super) fn from_base64(media_type: String, encoded: &str) -> Self {
        if encoded.len() > MAX_ENCODED {
            let key = hash_bytes(&media_type, encoded.as_bytes());
            return Self::broken(key, media_type, "image is too large");
        }
        let Some(bytes) = crate::util::base64::decode(encoded) else {
            let key = hash_bytes(&media_type, encoded.as_bytes());
            return Self::broken(key, media_type, "invalid base64 image data");
        };
        Self::from_bytes(media_type, bytes)
    }

    fn broken(key: u64, media_type: String, reason: impl Into<String>) -> Self {
        Self(Arc::new(ImageInner {
            key,
            media_type,
            bytes: Vec::new(),
            error: Some(reason.into()),
            thumb: OnceLock::new(),
        }))
    }

    fn key(&self) -> u64 {
        self.0.key
    }

    fn media_type(&self) -> &str {
        &self.0.media_type
    }

    fn error(&self) -> Option<&str> {
        self.0.error.as_deref()
    }

    fn bytes(&self) -> &[u8] {
        &self.0.bytes
    }

    fn thumbnail(&self) -> Result<&Thumb, String> {
        match self.0.thumb.get_or_init(|| self.build_thumb()) {
            Ok(thumb) => Ok(thumb),
            Err(error) => Err(error.clone()),
        }
    }

    fn build_thumb(&self) -> Result<Thumb, String> {
        let image = self.decode_rgba()?;
        let (width, height) = image.dimensions();
        let scale =
            (THUMB_PIXELS as f64 / f64::from(width)).min(THUMB_PIXELS as f64 / f64::from(height));
        let dw = (f64::from(width) * scale)
            .round()
            .clamp(1.0, THUMB_PIXELS as f64) as u32;
        let dh = (f64::from(height) * scale)
            .round()
            .clamp(1.0, THUMB_PIXELS as f64) as u32;
        let resized =
            image::imageops::resize(&image, dw, dh, image::imageops::FilterType::Triangle);
        let pad = pad_pixel();
        let mut canvas = vec![pad; (THUMB_PIXELS * THUMB_PIXELS) as usize];
        let ox = (THUMB_PIXELS - dw) / 2;
        let oy = (THUMB_PIXELS - dh) / 2;
        for y in 0..dh {
            for x in 0..dw {
                let pixel = composite(resized.get_pixel(x, y).0, pad);
                let at = ((oy + y) * THUMB_PIXELS + ox + x) as usize;
                canvas[at] = pixel;
            }
        }
        let mut cells = Vec::with_capacity((THUMB_COLS * THUMB_ROWS) as usize);
        for row in 0..THUMB_ROWS as usize {
            for col in 0..THUMB_COLS as usize {
                let top = canvas[(row * 2) * THUMB_PIXELS as usize + col];
                let bottom = canvas[(row * 2 + 1) * THUMB_PIXELS as usize + col];
                cells.push((top, bottom));
            }
        }
        Ok(Thumb { cells })
    }

    fn decode_rgba(&self) -> Result<image::RgbaImage, String> {
        if let Some(error) = self.error() {
            return Err(error.to_string());
        }
        decode_rgba(self.bytes())
    }
}

/// Reads a local image file after checking that it is an ordinary file within
/// the same byte, dimension and pixel limits as a pasted image.
pub(super) fn load_local(path: &Path) -> Result<ImageRef, String> {
    let meta = std::fs::symlink_metadata(path).map_err(|error| error.to_string())?;
    if meta.file_type().is_symlink() {
        return Err("symlinked images are not read".into());
    }
    if !meta.is_file() {
        return Err("not a regular file".into());
    }
    if meta.len() > MAX_BYTES as u64 {
        return Err(format!(
            "image is too large ({} MiB limit)",
            MAX_BYTES / (1024 * 1024)
        ));
    }
    let file = File::open(path).map_err(|error| error.to_string())?;
    let meta = file.metadata().map_err(|error| error.to_string())?;
    if !meta.is_file() {
        return Err("not a regular file".into());
    }
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    file.take(MAX_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    if bytes.len() > MAX_BYTES {
        return Err(format!(
            "image is too large ({} MiB limit)",
            MAX_BYTES / (1024 * 1024)
        ));
    }
    let format = image::guess_format(&bytes).map_err(|error| error.to_string())?;
    let media_type = match format {
        image::ImageFormat::Png => "image/png",
        image::ImageFormat::Jpeg => "image/jpeg",
        image::ImageFormat::Gif => "image/gif",
        image::ImageFormat::WebP => "image/webp",
        image::ImageFormat::Bmp => "image/bmp",
        _ => return Err("unsupported image format".into()),
    };
    decode_dimensions(&bytes)?;
    Ok(ImageRef::from_bytes(media_type.to_string(), bytes))
}

fn limits() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_DIM);
    limits.max_image_height = Some(MAX_DIM);
    limits.max_alloc = Some(MAX_ALLOC);
    limits
}

fn check_dimensions(width: u32, height: u32) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err("image has no pixels".into());
    }
    if width > MAX_DIM || height > MAX_DIM {
        return Err(format!("image is larger than {MAX_DIM}x{MAX_DIM}"));
    }
    if u64::from(width) * u64::from(height) > MAX_PIXELS {
        return Err("image has too many pixels".into());
    }
    Ok(())
}

fn decode_dimensions(bytes: &[u8]) -> Result<(u32, u32), String> {
    let mut reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|error| error.to_string())?;
    reader.limits(limits());
    let (width, height) = reader
        .into_dimensions()
        .map_err(|error| error.to_string())?;
    check_dimensions(width, height)?;
    Ok((width, height))
}

fn decode_rgba(bytes: &[u8]) -> Result<image::RgbaImage, String> {
    if bytes.is_empty() {
        return Err("empty image".into());
    }
    decode_dimensions(bytes)?;
    let mut reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|error| error.to_string())?;
    reader.limits(limits());
    let image = reader.decode().map_err(|error| error.to_string())?;
    Ok(image.to_rgba8())
}

#[derive(Clone, Copy)]
struct Sent {
    id: u32,
    width: u32,
    height: u32,
}

#[derive(Default)]
pub(super) struct ImageStore {
    sent: HashMap<u64, Sent>,
    sent_order: VecDeque<u64>,
    next_id: u32,
    decoded: VecDeque<(u64, Arc<image::RgbaImage>)>,
    decoded_bytes: usize,
    presented: Vec<Placement>,
}

impl ImageStore {
    pub(super) fn reset_sent(&mut self) {
        self.sent.clear();
        self.sent_order.clear();
        self.presented.clear();
    }

    pub(super) fn clear(&mut self) {
        self.sent.clear();
        self.sent_order.clear();
        self.presented.clear();
        self.decoded.clear();
        self.decoded_bytes = 0;
    }

    fn next_id(&mut self) -> u32 {
        self.next_id = self.next_id.wrapping_add(1);
        if self.next_id == 0 {
            self.next_id = 1;
        }
        self.next_id
    }

    fn decoded(&mut self, image: &ImageRef) -> Result<Arc<image::RgbaImage>, String> {
        if let Some(at) = self.decoded.iter().position(|(key, _)| *key == image.key())
            && let Some(entry) = self.decoded.remove(at)
        {
            let rgba = entry.1.clone();
            self.decoded.push_back(entry);
            return Ok(rgba);
        }
        let rgba = Arc::new(image.decode_rgba()?);
        let bytes = rgba.as_raw().len();
        self.decoded.push_back((image.key(), Arc::clone(&rgba)));
        self.decoded_bytes += bytes;
        while self.decoded.len() > DECODED_ENTRIES
            || (self.decoded_bytes > DECODED_BUDGET && self.decoded.len() > 1)
        {
            let Some((_, old)) = self.decoded.pop_front() else {
                break;
            };
            self.decoded_bytes = self.decoded_bytes.saturating_sub(old.as_raw().len());
        }
        Ok(rgba)
    }

    fn cached(&self, image: &ImageRef) -> Option<Sent> {
        self.sent.get(&image.key()).copied()
    }

    fn register(
        &mut self,
        image: &ImageRef,
        sent: Sent,
        out: &mut impl Write,
    ) -> std::io::Result<()> {
        self.sent.insert(image.key(), sent);
        self.sent_order.push_back(image.key());
        while self.sent_order.len() > SENT_ENTRIES {
            let Some(old) = self.sent_order.pop_front() else {
                break;
            };
            if let Some(evicted) = self.sent.remove(&old) {
                write!(out, "\x1b_Ga=d,d=I,i={},q=2\x1b\\", evicted.id)?;
            }
        }
        Ok(())
    }
    fn present(&mut self, placements: &[Placement]) -> std::io::Result<()> {
        if protocol() != Protocol::Kitty {
            return Ok(());
        }
        let mut out = std::io::stdout().lock();
        let had = PRESENTED.load(Ordering::Relaxed);
        if placements.is_empty() && !had {
            self.presented.clear();
            return Ok(());
        }
        if had && self.presented == placements {
            return Ok(());
        }
        out.write_all(b"\x1b_Ga=d,d=a,q=2\x1b\\")?;
        let mut any = false;
        for placement in placements {
            if placement.cols == 0 || placement.rows == 0 {
                continue;
            }
            let image = &placement.image;
            if let Some(sent) = self.cached(image) {
                let params = placement_params(&sent, placement);
                write!(
                    out,
                    "\x1b7\x1b[{};{}H\x1b_Ga=p,i={}{},q=2\x1b\\\x1b8",
                    placement.y as u32 + 1,
                    placement.x as u32 + 1,
                    sent.id,
                    params
                )?;
                any = true;
                continue;
            }
            if image.error().is_some() || image.bytes().is_empty() {
                continue;
            }
            let id = self.next_id();
            let png = image.media_type().eq_ignore_ascii_case("image/png")
                && image.bytes().starts_with(b"\x89PNG\r\n\x1a\n");
            let (format, width, height, rgba) = if png {
                let Ok((width, height)) = decode_dimensions(image.bytes()) else {
                    continue;
                };
                (WireFormat::Png, width, height, None)
            } else {
                let Ok(rgba) = self.decoded(image) else {
                    continue;
                };
                let (width, height) = rgba.dimensions();
                (WireFormat::Rgba, width, height, Some(rgba))
            };
            let sent = Sent { id, width, height };
            let params = placement_params(&sent, placement);
            write!(
                out,
                "\x1b7\x1b[{};{}H",
                placement.y as u32 + 1,
                placement.x as u32 + 1
            )?;
            match format {
                WireFormat::Png => {
                    let head = format!("a=T,t=d,f=100,i={id},q=2{params}");
                    write_transmit(&mut out, &head, image.bytes())?;
                }
                WireFormat::Rgba => {
                    let rgba = rgba.expect("decoded RGBA data for a non-PNG image");
                    let head = format!("a=T,t=d,f=32,i={id},q=2,s={width},v={height}{params}");
                    write_transmit(&mut out, &head, rgba.as_raw())?;
                }
            }
            out.write_all(b"\x1b8")?;
            self.register(image, sent, &mut out)?;
            any = true;
        }
        out.flush()?;
        self.presented = placements.to_vec();
        PRESENTED.store(any, Ordering::Relaxed);
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum WireFormat {
    Png,
    Rgba,
}

fn write_transmit(out: &mut impl Write, head: &str, data: &[u8]) -> std::io::Result<()> {
    let encoded = crate::util::base64::encode(data);
    let chunks = encoded.len().div_ceil(4096).max(1);
    for (index, chunk) in encoded.as_bytes().chunks(4096).enumerate() {
        let more = index + 1 < chunks;
        if index == 0 {
            write!(out, "\x1b_G{head},m={};", u8::from(more))?;
        } else {
            write!(out, "\x1b_Gm={};", u8::from(more))?;
        }
        out.write_all(chunk)?;
        out.write_all(b"\x1b\\")?;
    }
    Ok(())
}

fn placement_params(sent: &Sent, placement: &Placement) -> String {
    let mut params = format!(",c={},r={},C=1", placement.cols, placement.rows);
    if let Some(source) = placement.source {
        let x = source.x.min(sent.width.saturating_sub(1));
        let y = source.y.min(sent.height.saturating_sub(1));
        let w = source.w.min(sent.width.saturating_sub(x)).max(1);
        let h = source.h.min(sent.height.saturating_sub(y)).max(1);
        params.push_str(&format!(",x={x},y={y},w={w},h={h}"));
    }
    params
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Placement {
    image: ImageRef,
    x: u16,
    y: u16,
    cols: u16,
    rows: u16,
    source: Option<SourceRect>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SourceRect {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

impl Placement {
    pub(super) fn thumbnail(image: ImageRef, x: u16, y: u16) -> Self {
        Self {
            image,
            x,
            y,
            cols: THUMB_COLS,
            rows: THUMB_ROWS,
            source: None,
        }
    }

    fn cropped(image: ImageRef, x: u16, y: u16, cols: u16, rows: u16, source: SourceRect) -> Self {
        Self {
            image,
            x,
            y,
            cols,
            rows,
            source: Some(source),
        }
    }
}

pub(super) struct Hit {
    x: u16,
    y: u16,
    width: u16,
    height: u16,
    index: usize,
}

impl Hit {
    pub(super) fn new(x: u16, y: u16, width: u16, height: u16, index: usize) -> Self {
        Self {
            x,
            y,
            width,
            height,
            index,
        }
    }

    pub(super) fn at(&self, column: u16, row: u16) -> bool {
        column >= self.x
            && column < self.x.saturating_add(self.width)
            && row >= self.y
            && row < self.y.saturating_add(self.height)
    }

    pub(super) fn index(&self) -> usize {
        self.index
    }

    #[cfg(test)]
    pub(super) fn center(&self) -> (u16, u16) {
        (self.x + self.width / 2, self.y + self.height / 2)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Protocol {
    Kitty,
    HalfBlock,
}

static PROTOCOL: OnceLock<Protocol> = OnceLock::new();
static PRESENTED: AtomicBool = AtomicBool::new(false);

fn detect_protocol_from(
    term: Option<&str>,
    program: Option<&str>,
    kitty: bool,
    wezterm: bool,
    herdr: bool,
    forced: Option<&str>,
) -> Protocol {
    if let Some(forced) = forced {
        match forced.trim().to_ascii_lowercase().as_str() {
            "kitty" => return Protocol::Kitty,
            "halfblock" | "halfblocks" => return Protocol::HalfBlock,
            _ => {}
        }
    }
    let term = term.unwrap_or("").to_lowercase();
    let program = program.unwrap_or("").to_lowercase();
    if kitty
        || wezterm
        || herdr
        || program == "ghostty"
        || program == "wezterm"
        || term.contains("kitty")
        || term.contains("ghostty")
    {
        Protocol::Kitty
    } else {
        Protocol::HalfBlock
    }
}

fn protocol() -> Protocol {
    *PROTOCOL.get_or_init(|| {
        let term = std::env::var("TERM").ok();
        let program = std::env::var("TERM_PROGRAM").ok();
        let forced = std::env::var("RH_IMAGE_PROTOCOL").ok();
        let kitty = std::env::var_os("KITTY_WINDOW_ID").is_some();
        let wezterm = std::env::var_os("WEZTERM_EXECUTABLE").is_some();
        let herdr =
            std::env::var_os("HERDR_ENV").is_some() || std::env::var_os("HC_TERMINAL_ID").is_some();
        detect_protocol_from(
            term.as_deref(),
            program.as_deref(),
            kitty,
            wezterm,
            herdr,
            forced.as_deref(),
        )
    })
}

pub(super) fn reset_terminal() {
    if protocol() == Protocol::Kitty {
        let mut out = std::io::stdout().lock();
        let _ = out.write_all(b"\x1b_Ga=d,d=A,q=2\x1b\\");
        let _ = out.flush();
    }
    PRESENTED.store(false, Ordering::Relaxed);
}

pub(super) fn present(store: &mut ImageStore, placements: &[Placement]) -> std::io::Result<()> {
    store.present(placements)
}

pub(super) enum ViewerStep {
    Keep,
    Close,
}

pub(super) struct ImageViewer {
    images: Vec<ImageRef>,
    at: usize,
    zoom: f64,
}

impl ImageViewer {
    pub(super) fn new(images: Vec<ImageRef>, at: usize) -> Self {
        let at = at.min(images.len().saturating_sub(1));
        Self {
            images,
            at,
            zoom: ZOOM_MIN,
        }
    }

    pub(super) fn key(&mut self, key: KeyEvent) -> ViewerStep {
        if key.kind == KeyEventKind::Release {
            return ViewerStep::Keep;
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc => return ViewerStep::Close,
            KeyCode::Char('q' | 'Q') if !ctrl => return ViewerStep::Close,
            KeyCode::Char('c') if ctrl => return ViewerStep::Close,
            KeyCode::Left | KeyCode::Up | KeyCode::Char('h' | 'k') | KeyCode::BackTab => {
                self.previous()
            }
            KeyCode::Right | KeyCode::Down | KeyCode::Char('l' | 'j') | KeyCode::Tab => self.next(),
            KeyCode::Char('+') | KeyCode::Char('=') => self.zoom_in(),
            KeyCode::Char('-') | KeyCode::Char('_') => self.zoom_out(),
            KeyCode::Char('0') => self.zoom = ZOOM_MIN,
            KeyCode::Home => self.at = 0,
            KeyCode::End => self.at = self.images.len().saturating_sub(1),
            _ => {}
        }
        ViewerStep::Keep
    }

    pub(super) fn zoom_in(&mut self) {
        self.zoom = (self.zoom * ZOOM_STEP).min(ZOOM_MAX);
    }

    pub(super) fn zoom_out(&mut self) {
        self.zoom = (self.zoom / ZOOM_STEP).max(ZOOM_MIN);
    }

    fn previous(&mut self) {
        if !self.images.is_empty() {
            self.at = if self.at == 0 {
                self.images.len() - 1
            } else {
                self.at - 1
            };
        }
    }

    fn next(&mut self) {
        if !self.images.is_empty() {
            self.at = (self.at + 1) % self.images.len();
        }
    }

    pub(super) fn render(
        &mut self,
        frame: &mut Frame,
        area: Rect,
        store: &mut ImageStore,
        placements: &mut Vec<Placement>,
    ) {
        if area.width < 12 || area.height < 4 {
            frame.render_widget(Paragraph::new("rh: the terminal is too small"), area);
            return;
        }
        frame.render_widget(Clear, area);
        let width = area.width as usize;
        let header = TextLine::from(TextSpan::styled(
            line::cut(
                &format!(
                    " Image {}/{} · {}% · {}",
                    self.at + 1,
                    self.images.len(),
                    (self.zoom * 100.0).round() as u32,
                    self.images
                        .get(self.at)
                        .map(ImageRef::media_type)
                        .unwrap_or("image")
                ),
                width,
            ),
            line::dim(),
        ));
        frame.render_widget(
            Paragraph::new(header),
            Rect {
                x: area.x,
                y: area.y,
                width: area.width,
                height: 1,
            },
        );
        let footer = TextLine::from(TextSpan::styled(
            line::cut(
                " ←/→ or ↑/↓ switch · wheel or +/- zoom · 0 fit · esc close",
                width,
            ),
            line::dim(),
        ));
        frame.render_widget(
            Paragraph::new(footer),
            Rect {
                x: area.x,
                y: area.y + area.height - 1,
                width: area.width,
                height: 1,
            },
        );
        let inner = Rect {
            x: area.x,
            y: area.y + 1,
            width: area.width,
            height: area.height - 2,
        };
        let Some(image) = self.images.get(self.at).cloned() else {
            return;
        };
        let rgba = match store.decoded(&image) {
            Ok(rgba) => rgba,
            Err(error) => {
                let message = line::cut(
                    &format!(" Could not render the image: {error}"),
                    inner.width as usize,
                );
                frame.render_widget(
                    Paragraph::new(TextLine::from(TextSpan::styled(message, line::warn()))),
                    inner,
                );
                return;
            }
        };
        let vp_w = u32::from(inner.width);
        let vp_h = u32::from(inner.height) * 2;
        if vp_w == 0 || vp_h == 0 {
            return;
        }
        let iw = rgba.width().max(1);
        let ih = rgba.height().max(1);
        let scale = (f64::from(vp_w) / f64::from(iw)).min(f64::from(vp_h) / f64::from(ih));
        let base_w = (f64::from(iw) * scale).floor().max(1.0) as u32;
        let base_h = (f64::from(ih) * scale).floor().max(1.0) as u32;
        let disp_w = (f64::from(base_w) * self.zoom).round().max(1.0) as u32;
        let disp_h = (f64::from(base_h) * self.zoom).round().max(1.0) as u32;
        let vis_w = disp_w.min(vp_w);
        let vis_h = disp_h.min(vp_h);
        let src_w =
            ((f64::from(iw) * f64::from(vis_w) / f64::from(disp_w)).round() as u32).clamp(1, iw);
        let src_h =
            ((f64::from(ih) * f64::from(vis_h) / f64::from(disp_h)).round() as u32).clamp(1, ih);
        let src_x = (iw - src_w) / 2;
        let src_y = (ih - src_h) / 2;
        let cell_rows = vis_h.div_ceil(2) as u16;
        let off_x = inner.width.saturating_sub(vis_w as u16) / 2;
        let off_y = inner.height.saturating_sub(cell_rows) / 2;
        let crop = image::imageops::crop_imm(&*rgba, src_x, src_y, src_w, src_h).to_image();
        let scaled =
            image::imageops::resize(&crop, vis_w, vis_h, image::imageops::FilterType::Triangle);
        let pad = pad_pixel();
        let mut lines = Vec::with_capacity(cell_rows as usize);
        for row in 0..u32::from(cell_rows) {
            let mut spans = Vec::with_capacity(vis_w as usize);
            for col in 0..vis_w {
                let top = composite(scaled.get_pixel(col, row * 2).0, pad);
                let bottom = if row * 2 + 1 < vis_h {
                    composite(scaled.get_pixel(col, row * 2 + 1).0, pad)
                } else {
                    pad
                };
                spans.push(TextSpan::styled(
                    "▀",
                    Style::new().fg(rgb(top)).bg(rgb(bottom)),
                ));
            }
            lines.push(TextLine::from(spans));
        }
        let image_rect = Rect {
            x: inner.x + off_x,
            y: inner.y + off_y,
            width: vis_w as u16,
            height: cell_rows,
        };
        frame.render_widget(Paragraph::new(lines), image_rect);
        placements.push(Placement::cropped(
            image,
            image_rect.x,
            image_rect.y,
            vis_w as u16,
            cell_rows,
            SourceRect {
                x: src_x,
                y: src_y,
                w: src_w,
                h: src_h,
            },
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crossterm::event::KeyEvent;

    fn png(width: u32, height: u32, color: [u8; 4]) -> Vec<u8> {
        let image = image::RgbaImage::from_pixel(width, height, image::Rgba(color));
        let mut out = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(image)
            .write_to(&mut out, image::ImageFormat::Png)
            .unwrap();
        out.into_inner()
    }

    #[test]
    fn thumbnails_are_six_by_three_half_block_cells() {
        let image = ImageRef::from_bytes("image/png".into(), png(16, 8, [255, 0, 0, 255]));
        let thumb = image.thumbnail().expect("a valid PNG");
        assert_eq!(thumb.cells.len(), 18);
        for row in 0..3 {
            let spans = thumb_row(&image, row);
            assert_eq!(spans.len(), 6);
            assert!(spans.iter().all(|span| span.text == "▀"));
        }
    }

    #[test]
    fn broken_images_keep_a_fixed_size_placeholder() {
        let image = ImageRef::from_base64("image/png".into(), "abc");
        assert!(image.thumbnail().is_err());
        for row in 0..3 {
            let spans = thumb_row(&image, row);
            let width: usize = spans.iter().map(|span| line::width(&span.text)).sum();
            assert_eq!(width, 6);
        }
    }

    #[test]
    fn over_limit_dimensions_and_pixel_counts_are_rejected() {
        assert!(check_dimensions(MAX_DIM, 1).is_ok());
        assert!(check_dimensions(MAX_DIM + 1, 1).is_err());
        assert!(check_dimensions(1, MAX_DIM + 1).is_err());
        assert!(check_dimensions(3000, 3001).is_err());
        let bytes = png(MAX_DIM + 1, 1, [10, 20, 30, 255]);
        let image = ImageRef::from_bytes("image/png".into(), bytes);
        assert!(image.thumbnail().is_err());
    }

    #[test]
    fn transmitted_image_cache_is_bounded_and_frees_evicted_images() {
        let mut store = ImageStore::default();
        let mut out = Vec::new();
        for id in 1..=(SENT_ENTRIES as u32 + 1) {
            let bytes = png(2, 2, [id as u8, 0, 0, 255]);
            let image = ImageRef::from_bytes("image/png".into(), bytes);
            store
                .register(
                    &image,
                    Sent {
                        id,
                        width: 2,
                        height: 2,
                    },
                    &mut out,
                )
                .unwrap();
        }
        assert_eq!(store.sent.len(), SENT_ENTRIES);
        assert_eq!(store.sent_order.len(), SENT_ENTRIES);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("a=d,d=I,i="), "old image data is freed");
    }

    #[test]
    fn herdr_with_ghostty_and_no_query_response_uses_kitty() {
        assert_eq!(
            detect_protocol_from(Some("dumb"), Some("ghostty"), false, false, false, None),
            Protocol::Kitty
        );
        assert_eq!(
            detect_protocol_from(Some("dumb"), Some("ghostty"), false, false, true, None),
            Protocol::Kitty
        );
    }

    #[test]
    fn kitty_transmit_chunks_payloads_and_keeps_the_format() {
        let data = vec![0u8; 8192];
        let mut out = Vec::new();
        let head = "a=T,t=d,f=100,i=7,q=2,c=6,r=3,C=1";
        write_transmit(&mut out, head, &data).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("\x1b_Ga=T,t=d,f=100,i=7,q=2,c=6,r=3,C=1,m=1;"));
        assert_eq!(text.matches("\x1b_G").count(), 3);
        assert!(text.contains("\x1b_Gm=1;"));
        assert!(text.contains("\x1b_Gm=0;"));
        let mut rgba = Vec::new();
        let head = "a=T,t=d,f=32,i=9,q=2,s=2,v=3,c=6,r=3,C=1";
        write_transmit(&mut rgba, head, &[0u8; 24]).unwrap();
        let text = String::from_utf8(rgba).unwrap();
        assert!(text.contains("f=32,i=9,q=2,s=2,v=3,c=6,r=3,C=1,m=0"));
    }

    #[test]
    fn local_images_respect_regular_file_format_and_size_limits() {
        let dir = std::env::temp_dir().join(format!("rhand-image-local-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let png_path = dir.join("ok.png");
        std::fs::write(&png_path, png(8, 8, [1, 2, 3, 255])).unwrap();
        assert_eq!(load_local(&png_path).unwrap().media_type(), "image/png");
        let text_path = dir.join("notes.png");
        std::fs::write(&text_path, b"not an image").unwrap();
        assert!(load_local(&text_path).is_err());
        let link = dir.join("link.png");
        std::os::unix::fs::symlink(&png_path, &link).unwrap();
        assert!(load_local(&link).is_err());
        assert!(load_local(&dir).is_err());
        let huge = dir.join("huge.png");
        let mut bytes = png(1, 1, [0, 0, 0, 255]);
        bytes.resize(MAX_BYTES + 1, 0);
        std::fs::write(&huge, bytes).unwrap();
        assert!(load_local(&huge).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn oversized_images_are_rejected_before_decoding() {
        let huge = vec![0u8; MAX_BYTES + 1];
        let image = ImageRef::from_bytes("image/png".into(), huge);
        assert!(image.error().is_some());
        let encoded = "A".repeat(MAX_ENCODED + 4);
        let image = ImageRef::from_base64("image/png".into(), &encoded);
        assert!(image.error().is_some());
    }

    #[test]
    fn viewer_switches_images_and_clamps_zoom() {
        let one = ImageRef::from_bytes("image/png".into(), png(4, 4, [255, 0, 0, 255]));
        let two = ImageRef::from_bytes("image/png".into(), png(4, 4, [0, 255, 0, 255]));
        let mut viewer = ImageViewer::new(vec![one, two], 0);
        viewer.key(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));
        assert_eq!(viewer.at, 1);
        viewer.key(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));
        assert_eq!(viewer.at, 0);
        viewer.key(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE));
        assert_eq!(viewer.at, 1);
        for _ in 0..20 {
            viewer.zoom_in();
        }
        assert_eq!(viewer.zoom, ZOOM_MAX);
        for _ in 0..20 {
            viewer.zoom_out();
        }
        assert_eq!(viewer.zoom, ZOOM_MIN);
        assert!(matches!(
            viewer.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)),
            ViewerStep::Close
        ));
    }

    #[test]
    fn kitty_detection_uses_known_terminals_and_an_override() {
        assert_eq!(
            detect_protocol_from(Some("xterm-kitty"), None, false, false, false, None),
            Protocol::Kitty
        );
        assert_eq!(
            detect_protocol_from(
                Some("xterm-256color"),
                Some("ghostty"),
                false,
                false,
                false,
                None
            ),
            Protocol::Kitty
        );
        assert_eq!(
            detect_protocol_from(None, None, false, false, true, None),
            Protocol::Kitty
        );
        assert_eq!(
            detect_protocol_from(Some("xterm-256color"), None, false, false, false, None),
            Protocol::HalfBlock
        );
        assert_eq!(
            detect_protocol_from(
                Some("xterm-kitty"),
                None,
                false,
                false,
                false,
                Some("halfblocks")
            ),
            Protocol::HalfBlock
        );
        assert_eq!(
            detect_protocol_from(Some("dumb"), None, false, false, false, Some("kitty")),
            Protocol::Kitty
        );
    }
}
