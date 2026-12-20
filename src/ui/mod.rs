//! Everything that talks to the user: the full-screen TUI, the line REPL they
//! share, the feed, the Markdown renderer and the input editor.

pub mod app;
pub mod feed;
pub mod format;
pub mod help;
pub mod image;
pub mod input;
pub mod line;
pub mod markdown;
pub mod overlay;
pub mod repl;
pub mod theme;
mod tool_images;
pub mod tui;
