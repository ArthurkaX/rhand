//! Image thumbnails in the composer, the full-screen viewer and terminal
//! graphics presentation hooks.

use super::*;

/// Whether a tool result finished successfully enough to trust its local image paths.
pub(in crate::ui) fn tool_result_succeeded(result: &crate::runtime::events::ToolResult) -> bool {
    result.error.is_none() && !result.timed_out && !result.cancelled && result.exit == Some(0)
}

impl App {
    /// Loads local images for a finished tool result and attaches them to its call.
    pub(in crate::ui) fn attach_tool_images(
        &mut self,
        n: u32,
        command: &str,
        explicit: Option<&str>,
        succeeded: bool,
    ) {
        if !succeeded {
            return;
        }
        let paths = crate::ui::tool_images::image_paths(command, explicit, &self.cwd);
        let mut fresh = Vec::new();
        for path in paths {
            let Ok(image) = image::load_local(&path) else {
                continue;
            };
            if self.tool_images_seen.iter().any(|seen| seen == &image)
                || fresh.iter().any(|seen: &ImageRef| seen == &image)
            {
                continue;
            }
            fresh.push(image);
        }
        if !fresh.is_empty() && self.feed.attach_tool_images(n, fresh.clone()) {
            self.tool_images_seen.extend(fresh);
        }
    }

    pub(in crate::ui) fn present_images(&mut self) -> std::io::Result<()> {
        image::present(&mut self.image_store, &self.image_placements)
    }

    pub(in crate::ui) fn reset_terminal_images(&mut self) {
        image::reset_terminal();
        self.image_store.reset_sent();
        self.image_placements.clear();
    }

    pub(in crate::ui) fn pending_images(&self) -> Vec<ImageRef> {
        const PREFIX: &str = "[Image #";
        let text = self.input.text();
        let mut images = Vec::new();
        let mut at = 0usize;
        while let Some(relative) = text[at..].find(PREFIX) {
            let start = at + relative + PREFIX.len();
            let Some(end_relative) = text[start..].find(']') else {
                break;
            };
            let end = start + end_relative;
            let digits = &text[start..end];
            if let Ok(number) = digits.parse::<u32>()
                && let Some(image) = self.images.get(&number)
            {
                images.push(image.image.clone());
            }
            at = end + 1;
        }
        images
    }

    fn all_images(&self) -> Vec<ImageRef> {
        let mut images = self.feed.images();
        images.extend(self.pending_images());
        images
    }

    pub(in crate::ui) fn open_latest_image(&mut self) {
        let images = self.all_images();
        if images.is_empty() {
            self.flash("No images in this session");
            return;
        }
        let at = images.len() - 1;
        self.open_image_viewer(images, at);
    }

    pub(in crate::ui) fn open_image_viewer_at(&mut self, index: Option<usize>) {
        let images = self.all_images();
        if images.is_empty() {
            self.flash("No images in this session");
            return;
        }
        let at = index
            .map(|i| i.min(images.len() - 1))
            .unwrap_or(images.len() - 1);
        self.open_image_viewer(images, at);
    }

    pub(in crate::ui) fn open_image_viewer(&mut self, images: Vec<ImageRef>, at: usize) {
        self.menu = None;
        self.overlay = Overlay::Image(image::ImageViewer::new(images, at));
    }

    pub(in crate::ui) fn viewer_zoom(&mut self, zoom_in: bool) {
        if let Overlay::Image(viewer) = &mut self.overlay {
            if zoom_in {
                viewer.zoom_in();
            } else {
                viewer.zoom_out();
            }
        }
    }

    pub(in crate::ui) fn image_hit(&self, column: u16, row: u16) -> Option<usize> {
        self.image_hits
            .iter()
            .find(|hit| hit.at(column, row))
            .map(image::Hit::index)
    }
}
