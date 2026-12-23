// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::sync::Arc;

use axum::{
    Json, Router,
    extract::State,
    http::{HeaderMap, Method},
    response::{IntoResponse, Response},
    routing::post,
};
use dynamo_runtime::pipeline::Context;
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::RouteDoc;
use super::metadata::{RenderOnly, RequestProtocol, extract_metadata_from_http};
use super::openai::{
    ErrorMessage, ErrorResponse, check_for_backend_error, get_body_limit, get_or_create_request_id,
};
use super::service_v2::{self, BackendErrorCheck};
use crate::model_card::ModelDeploymentCard;
use crate::protocols::openai::chat_completions::NvCreateChatCompletionRequest;
use crate::tokenizers::Tokenizer;

/// SGLang's `/tokenize` and `/detokenize`, which the replaced front's engines
/// served: a chat request's prompt as the chat engine renders it, or texts and
/// token ids through the model's tokenizer.
///
/// Messages are rendered by the chat engine with the request-context marker
/// [`RenderOnly::Tokenize`], so the tokens are exactly the prompt a generation
/// request with the same input sends to a worker; the count is their number.
/// Texts are encoded, and token ids decoded, with the tokenizer of the model's
/// deployment card.
pub(crate) struct TokenizeService {
    state: Arc<service_v2::State>,
    map_tokenizers: parking_lot::Mutex<HashMap<String, Tokenizer>>,
}

/// Body of `/tokenize`, as SGLang's `TokenizeRequest` reads it.
#[derive(Debug, Deserialize)]
struct TokenizeRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    prompt: Option<TextInput>,
    #[serde(default)]
    messages: Option<Vec<Value>>,
    #[serde(default)]
    add_generation_prompt: Option<bool>,
    /// The chat fields that shape the rendered prompt: `tools`,
    /// `tool_choice`, `reasoning_effort`, `chat_template_kwargs`,
    /// `continue_final_message` and the like. SGLang's `add_special_tokens`
    /// is taken out: a text encodes as the card's tokenizer encodes it
    /// (Kimi's adds no special tokens), and a rendered prompt holds its own.
    #[serde(flatten)]
    map_chat_fields: Map<String, Value>,
}

/// Body of `/detokenize`, as SGLang's `DetokenizeRequest` reads it.
#[derive(Debug, Deserialize)]
struct DetokenizeRequest {
    #[serde(default)]
    model: Option<String>,
    tokens: TokenIdsInput,
    #[serde(default = "TokenizeService::default_true")]
    skip_special_tokens: bool,
}

/// One text or a batch of texts.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum TextInput {
    One(String),
    Batch(Vec<String>),
}

/// One token id sequence or a batch of them.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum TokenIdsInput {
    One(Vec<u32>),
    Batch(Vec<Vec<u32>>),
}

/// Answer of `/tokenize`: `tokens` and `count` are lists for a batch of texts.
#[derive(Debug, Serialize)]
struct TokenizeResponse {
    tokens: Value,
    count: Value,
    max_model_len: u32,
}

/// Answer of `/detokenize`: `text` is a list for a batch of sequences.
#[derive(Debug, Serialize)]
struct DetokenizeResponse {
    text: Value,
}

impl TokenizeService {
    /// Path of the tokenize endpoint.
    pub(crate) const PATH_TOKENIZE: &str = "/tokenize";
    /// Path of the detokenize endpoint.
    pub(crate) const PATH_DETOKENIZE: &str = "/detokenize";
    /// SGLang's `/v1` spelling of [`Self::PATH_TOKENIZE`].
    pub(crate) const PATH_V1_TOKENIZE: &str = "/v1/tokenize";
    /// SGLang's `/v1` spelling of [`Self::PATH_DETOKENIZE`].
    pub(crate) const PATH_V1_DETOKENIZE: &str = "/v1/detokenize";
    /// Output cap of the chat request the prompt is rendered from.
    const MAX_TOKENS: u32 = 1;
    /// `nvext.extra_fields` entry that asks for the prompt token ids.
    const EXTRA_FIELD_PROMPT_TOKEN_IDS: &str = "prompt_token_ids";
    /// SGLang's refusal of a request with both or neither input.
    const MESSAGE_ONE_INPUT: &str = "Exactly one of 'prompt' or 'messages' must be provided.";
    /// SGLang's refusal of `add_generation_prompt` without a Jinja template.
    const MESSAGE_GENERATION_PROMPT: &str =
        "add_generation_prompt is supported only with a Jinja chat template.";
    /// SGLang's switch for special tokens around an encoded text.
    const FIELD_ADD_SPECIAL_TOKENS: &str = "add_special_tokens";
    /// The model a request names when it names none and several are served.
    const MODEL_DEFAULT: &str = "default";

    /// The router serving the endpoints, with their documentation.
    pub(crate) fn router(state: Arc<service_v2::State>) -> (Vec<RouteDoc>, Router) {
        let service = Arc::new(Self {
            state,
            map_tokenizers: parking_lot::Mutex::new(HashMap::new()),
        });
        let list_docs = [
            Self::PATH_TOKENIZE,
            Self::PATH_V1_TOKENIZE,
            Self::PATH_DETOKENIZE,
            Self::PATH_V1_DETOKENIZE,
        ]
        .into_iter()
        .map(|path| RouteDoc::new(Method::POST, path))
        .collect();
        let router = Router::new()
            .route(Self::PATH_TOKENIZE, post(Self::handle_tokenize))
            .route(Self::PATH_V1_TOKENIZE, post(Self::handle_tokenize))
            .route(Self::PATH_DETOKENIZE, post(Self::handle_detokenize))
            .route(Self::PATH_V1_DETOKENIZE, post(Self::handle_detokenize))
            .layer(axum::extract::DefaultBodyLimit::max(get_body_limit()))
            .with_state(service);
        (list_docs, router)
    }

    fn default_true() -> bool {
        true
    }

    async fn handle_tokenize(
        State(service): State<Arc<Self>>,
        headers: HeaderMap,
        body: axum::body::Bytes,
    ) -> Result<Response, ErrorResponse> {
        let mut request: TokenizeRequest =
            serde_json::from_slice(&body).map_err(ErrorMessage::bad_request)?;
        request
            .map_chat_fields
            .remove(Self::FIELD_ADD_SPECIAL_TOKENS);
        let model = service.served_model(request.model.as_deref())?;
        let max_model_len = service.context_length(&model);
        let answer = match (request.prompt, request.messages) {
            (Some(prompt), None) => {
                let tokenizer = service.tokenizer(&model).await?;
                Self::encode_texts(&tokenizer, prompt)?
            }
            (None, Some(list_messages)) => {
                if request.add_generation_prompt.is_some() {
                    return Err(ErrorMessage::bad_request(Self::MESSAGE_GENERATION_PROMPT));
                }
                let list_tokens = service
                    .render(RenderRequest {
                        model,
                        list_messages,
                        map_chat_fields: request.map_chat_fields,
                        headers,
                    })
                    .await?;
                TokenizeResponse {
                    count: Value::from(list_tokens.len()),
                    tokens: Value::from(list_tokens),
                    max_model_len: 0,
                }
            }
            _ => return Err(ErrorMessage::bad_request(Self::MESSAGE_ONE_INPUT)),
        };
        Ok(Json(TokenizeResponse {
            max_model_len,
            ..answer
        })
        .into_response())
    }

    async fn handle_detokenize(
        State(service): State<Arc<Self>>,
        body: axum::body::Bytes,
    ) -> Result<Response, ErrorResponse> {
        let request: DetokenizeRequest =
            serde_json::from_slice(&body).map_err(ErrorMessage::bad_request)?;
        let model = service.served_model(request.model.as_deref())?;
        let tokenizer = service.tokenizer(&model).await?;
        let decode = |list_ids: &[u32]| {
            tokenizer
                .decode(list_ids, request.skip_special_tokens)
                .map(|decoded| decoded.as_str().to_owned())
                .map_err(|error| {
                    ErrorMessage::bad_request(format!(
                        "Error decoding tokens: {error}. Input tokens might be invalid for the model."
                    ))
                })
        };
        let text = match &request.tokens {
            TokenIdsInput::One(list_ids) => Value::from(decode(list_ids)?),
            TokenIdsInput::Batch(list_sequences) => Value::from(
                list_sequences
                    .iter()
                    .map(|list_ids| decode(list_ids))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        };
        Ok(Json(DetokenizeResponse { text }).into_response())
    }

    /// The served model a request names; a request naming none, or SGLang's
    /// placeholder, gets the one model served.
    ///
    /// # Errors
    ///
    /// The model-not-found answer when the model is not served.
    fn served_model(&self, requested: Option<&str>) -> Result<String, ErrorResponse> {
        let manager = self.state.manager();
        let requested =
            requested.filter(|model| !model.is_empty() && *model != Self::MODEL_DEFAULT);
        let model = match requested {
            Some(model) => manager.resolve_canonical_name(model),
            None => match manager.list_chat_completions_models().as_slice() {
                [model] => model.clone(),
                _ => Self::MODEL_DEFAULT.to_string(),
            },
        };
        if manager.list_chat_completions_models().contains(&model) {
            Ok(model)
        } else {
            Err(ErrorMessage::unknown_model(
                manager,
                requested.unwrap_or(&model),
            ))
        }
    }

    /// The deployment card a served model's workers registered.
    fn card(&self, model: &str) -> Option<ModelDeploymentCard> {
        let committed = self.state.manager().get_committed_model(model)?;
        committed
            .worker_sets()
            .first()
            .map(|worker_set| worker_set.card().clone())
    }

    /// The context window of a served model's deployment card, 0 when unknown.
    fn context_length(&self, model: &str) -> u32 {
        self.card(model)
            .map_or(0, |card| card.effective_context_length())
    }

    /// The tokenizer of a served model's deployment card, loaded once.
    ///
    /// # Errors
    ///
    /// A 500 when the card has no tokenizer that loads.
    async fn tokenizer(&self, model: &str) -> Result<Tokenizer, ErrorResponse> {
        if let Some(tokenizer) = self.map_tokenizers.lock().get(model) {
            return Ok(tokenizer.clone());
        }
        let card = self
            .card(model)
            .ok_or_else(|| ErrorMessage::unknown_model(self.state.manager(), model))?;
        let tokenizer = tokio::task::spawn_blocking(move || card.tokenizer())
            .await
            .map_err(|error| Self::failure(&error))?
            .map_err(|error| Self::failure(&error))?;
        self.map_tokenizers
            .lock()
            .insert(model.to_string(), tokenizer.clone());
        Ok(tokenizer)
    }

    /// Texts encoded with the model's tokenizer.
    ///
    /// # Errors
    ///
    /// A 400 when a text does not encode.
    fn encode_texts(
        tokenizer: &Tokenizer,
        prompt: TextInput,
    ) -> Result<TokenizeResponse, ErrorResponse> {
        let encode = |text: &str| {
            tokenizer
                .encode(text)
                .map(|encoding| encoding.token_ids().to_vec())
                .map_err(ErrorMessage::bad_request)
        };
        Ok(match prompt {
            TextInput::One(text) => {
                let list_ids = encode(&text)?;
                TokenizeResponse {
                    count: Value::from(list_ids.len()),
                    tokens: Value::from(list_ids),
                    max_model_len: 0,
                }
            }
            TextInput::Batch(list_texts) => {
                let list_encoded = list_texts
                    .iter()
                    .map(|text| encode(text))
                    .collect::<Result<Vec<_>, _>>()?;
                TokenizeResponse {
                    count: Value::from(list_encoded.iter().map(Vec::len).collect::<Vec<_>>()),
                    tokens: Value::from(list_encoded),
                    max_model_len: 0,
                }
            }
        })
    }

    /// The prompt token ids the chat engine renders for a chat request.
    ///
    /// # Errors
    ///
    /// The engine's error answer, a 400 for a malformed chat request, or a 500
    /// when the engine's answer carries no prompt token ids.
    async fn render(&self, render: RenderRequest) -> Result<Vec<u32>, ErrorResponse> {
        let mut map_chat_request = render.map_chat_fields;
        map_chat_request.insert("model".to_string(), Value::from(render.model.clone()));
        map_chat_request.insert("messages".to_string(), Value::from(render.list_messages));
        map_chat_request.insert("max_tokens".to_string(), Value::from(Self::MAX_TOKENS));
        map_chat_request.insert("stream".to_string(), Value::Bool(false));
        map_chat_request.insert(
            "nvext".to_string(),
            serde_json::json!({"extra_fields": [Self::EXTRA_FIELD_PROMPT_TOKEN_IDS]}),
        );
        let chat_request: NvCreateChatCompletionRequest =
            serde_json::from_value(Value::Object(map_chat_request))
                .map_err(ErrorMessage::bad_request)?;
        let metadata =
            extract_metadata_from_http(&render.headers).map_err(ErrorMessage::bad_request)?;
        let mut request = Context::with_id_and_metadata(
            chat_request,
            get_or_create_request_id(&render.headers),
            metadata,
        );
        RequestProtocol::Chat.mark(&mut request);
        RenderOnly::Tokenize.mark(&mut request);
        let engine = self
            .state
            .manager()
            .get_chat_completions_engine(&render.model)
            .map_err(|error| ErrorMessage::from_model_error(&error, self.state.manager()))?;
        let stream = engine
            .generate(request)
            .await
            .map_err(|error| ErrorMessage::from_anyhow(error, "Failed to tokenize"))?;
        let mut stream =
            check_for_backend_error(stream, BackendErrorCheck::UntilFirstEvent).await?;
        while let Some(annotated) = stream.next().await {
            if let Some(error) = annotated.error {
                return Err(ErrorMessage::from_anyhow(
                    error.into(),
                    "Failed to tokenize",
                ));
            }
            let list_ids = annotated
                .data
                .as_ref()
                .and_then(|chunk| chunk.nvext.as_ref())
                .and_then(|nvext| nvext.get(Self::EXTRA_FIELD_PROMPT_TOKEN_IDS))
                .cloned();
            if let Some(list_ids) = list_ids {
                return serde_json::from_value(list_ids).map_err(|error| Self::failure(&error));
            }
        }
        Err(Self::failure(
            &"the chat engine's answer carries no prompt token ids",
        ))
    }

    fn failure(error: &dyn std::fmt::Display) -> ErrorResponse {
        ErrorMessage::internal_server_error(&format!("tokenize failed: {error}"))
    }
}

/// A chat request whose prompt is rendered.
struct RenderRequest {
    model: String,
    list_messages: Vec<Value>,
    map_chat_fields: Map<String, Value>,
    headers: HeaderMap,
}
