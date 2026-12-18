//! Concrete provider construction. This is the only module that knows every
//! provider implementation, keeping `provider` free of them (and free of cycles).

use crate::config::{Config, ProviderKind};
use crate::provider::Provider;

pub fn build(cfg: &Config, client: reqwest::Client) -> Box<dyn Provider> {
    match cfg.provider {
        ProviderKind::Anthropic => Box::new(crate::anthropic::Anthropic::new(client, cfg.clone())),
        ProviderKind::Openai => Box::new(crate::openai::OpenAi::new(client, cfg.clone())),
    }
}
