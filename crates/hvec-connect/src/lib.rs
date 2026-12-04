//! Configurable connectors to chat models and embedding models.
//!
//! Two traits, [`ChatModel`] and [`Embedder`], sit behind named profiles in
//! a TOML [`Config`]. Switching providers is a flag, not a code change.

pub mod anthropic;
pub mod config;
pub mod error;
pub mod feed;
pub mod hash;
#[cfg(feature = "local")]
pub mod local;
pub mod openai;
pub mod prefix;
pub mod retry;
pub mod traits;

pub use config::{ChatProfile, ChatProvider, Config, EmbedProfile, EmbedProvider};
pub use error::{ConnectError, Result};
pub use traits::{Attempt, AttemptOutcome, ChatModel, ChatRequest, ChatResponse, Embedder, Message, Role, Usage};

use std::sync::Arc;

/// Build a chat model from a named profile in the config.
pub fn chat_model(config: &Config, profile_name: &str) -> Result<Arc<dyn ChatModel>> {
    let profile = config.chat_profile(profile_name)?;
    let model: Arc<dyn ChatModel> = match profile.provider {
        ChatProvider::Anthropic => Arc::new(anthropic::AnthropicChat::from_profile(profile_name, profile)?),
        ChatProvider::Openai => Arc::new(openai::OpenAiChat::from_profile(profile_name, profile)?),
    };
    Ok(model)
}

/// Build an embedder from a named profile in the config. Profiles with a
/// `query_prefix` or `document_prefix` come back wrapped so that
/// [`Embedder::embed_queries`] and [`Embedder::embed_documents`] apply them.
pub async fn embedder(config: &Config, profile_name: &str) -> Result<Arc<dyn Embedder>> {
    let profile = config.embed_profile(profile_name)?;
    let raw = raw_embedder(config, profile_name).await?;
    if profile.query_prefix.is_none() && profile.document_prefix.is_none() {
        return Ok(raw);
    }
    Ok(Arc::new(prefix::PrefixedEmbedder::new(
        raw,
        profile.query_prefix.as_deref(),
        profile.document_prefix.as_deref(),
    )))
}

async fn raw_embedder(config: &Config, profile_name: &str) -> Result<Arc<dyn Embedder>> {
    let profile = config.embed_profile(profile_name)?;
    let embedder: Arc<dyn Embedder> = match profile.provider {
        EmbedProvider::Openai => Arc::new(openai::OpenAiEmbedder::from_profile(profile_name, profile).await?),
        EmbedProvider::Hash => Arc::new(hash::HashEmbedder::from_profile(profile_name, profile)?),
        #[cfg(feature = "local")]
        EmbedProvider::Local => Arc::new(local::LocalEmbedder::from_profile(profile_name, profile).await?),
        #[cfg(not(feature = "local"))]
        EmbedProvider::Local => {
            return Err(ConnectError::FeatureDisabled {
                profile: profile_name.to_owned(),
                feature: "local",
            });
        }
    };
    Ok(embedder)
}
