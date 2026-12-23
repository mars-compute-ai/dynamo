// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::{Arc, LazyLock};

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use dynamo_runtime::config::env_is_truthy;
use serde_json::Value;

/// Prompt and cached tokens of one answer, as the vendor's usage headers state them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct UsageCounts {
    /// Prompt tokens, cached ones included.
    pub(crate) prompt_tokens: u64,
    /// Prompt tokens served from the prefix cache.
    pub(crate) cached_tokens: u64,
}

impl UsageCounts {
    /// The counts a whole JSON answer's `usage` states, for Chat Completions,
    /// Responses and Anthropic Messages answers; `None` for any other body.
    ///
    /// Anthropic's `input_tokens` leaves out cache reads, so they are added back
    /// to give the prompt in the Chat sense.
    pub(crate) fn from_answer(answer: &Value) -> Option<Self> {
        let usage = answer.get("usage")?;
        let count = |value: Option<&Value>| value.and_then(Value::as_u64);
        let object = answer.get("object").and_then(Value::as_str);
        let kind = answer.get("type").and_then(Value::as_str);
        match (object, kind) {
            (Some(ProviderHeaders::OBJECT_CHAT_COMPLETION), _) => Some(Self {
                prompt_tokens: count(usage.get("prompt_tokens"))?,
                cached_tokens: count(usage.pointer("/prompt_tokens_details/cached_tokens"))
                    .unwrap_or_default(),
            }),
            (Some(ProviderHeaders::OBJECT_RESPONSE), _) => Some(Self {
                prompt_tokens: count(usage.get("input_tokens"))?,
                cached_tokens: count(usage.pointer("/input_tokens_details/cached_tokens"))
                    .unwrap_or_default(),
            }),
            (_, Some(ProviderHeaders::TYPE_MESSAGE)) => {
                let cached_tokens = count(usage.get("cache_read_input_tokens")).unwrap_or_default();
                Some(Self {
                    prompt_tokens: count(usage.get("input_tokens"))? + cached_tokens,
                    cached_tokens,
                })
            }
            _ => None,
        }
    }
}

/// The response headers the customer gateway reads (requirements A8 and A10):
/// a request id on every answer, `X-Msh-ProviderDeployId` on every successful
/// answer of the generation routes, and `X-Msh-Usage-Prompt-Tokens` and
/// `X-Msh-Usage-Cached-Tokens` with the answer's prompt usage (stream
/// specification P0.18).
///
/// The chat processor sets the usage headers through the request's
/// [`super::response_headers::ResponseHeaders`] as it bills the prompt; a whole
/// JSON answer without them takes them from its `usage`. A request without
/// `x-request-id` gets one made of the configured prefix and random hex, which
/// its answer echoes; `traceparent` is left to Dynamo's tracing, which already
/// propagates it to the workers.
#[derive(Debug, Clone, Default)]
pub(crate) struct ProviderHeaders {
    deploy_id: Option<HeaderValue>,
    is_usage_enabled: bool,
    request_id_prefix: Option<String>,
    list_generation_paths: Vec<String>,
}

impl ProviderHeaders {
    /// Environment name of the deployment id announced on successful answers.
    pub(crate) const ENV_DEPLOY_ID: &str = "DYN_HTTP_PROVIDER_DEPLOY_ID";
    /// Environment switch of the usage headers; any truthy value turns them on.
    pub(crate) const ENV_USAGE_HEADERS: &str = "DYN_HTTP_USAGE_HEADERS";
    /// Environment name of the prefix of generated request ids; unset makes none.
    pub(crate) const ENV_REQUEST_ID_PREFIX: &str = "DYN_HTTP_REQUEST_ID_PREFIX";
    /// Header naming the deployment that served an answer.
    pub(crate) const HEADER_DEPLOY_ID: &str = "x-msh-providerdeployid";
    /// Header with the answer's prompt tokens, cached ones included.
    pub(crate) const HEADER_USAGE_PROMPT_TOKENS: &str = "x-msh-usage-prompt-tokens";
    /// Header with the answer's cached prompt tokens.
    pub(crate) const HEADER_USAGE_CACHED_TOKENS: &str = "x-msh-usage-cached-tokens";
    /// Request and response header of the request id.
    pub(crate) const HEADER_REQUEST_ID: &str = "x-request-id";
    /// Random bytes in a generated request id, written as twice as many hex digits.
    const REQUEST_ID_RANDOM_BYTES: usize = 12;
    /// Whole answers larger than this keep their body unread and get no usage headers.
    const ANSWER_MAX_BYTES: usize = 64 << 20;
    /// `object` of a Chat Completions answer.
    const OBJECT_CHAT_COMPLETION: &str = "chat.completion";
    /// `object` of a Responses answer.
    const OBJECT_RESPONSE: &str = "response";
    /// `type` of an Anthropic Messages answer.
    const TYPE_MESSAGE: &str = "message";

    /// The headers configured by the environment, or `None` when all are off.
    ///
    /// # Arguments
    ///
    /// * `list_generation_paths` - the Chat Completions, Responses and Messages
    ///   paths, whose successful answers carry the deployment and usage headers
    pub(crate) fn from_env(list_generation_paths: Vec<String>) -> Option<Self> {
        let deploy_id = std::env::var(Self::ENV_DEPLOY_ID)
            .ok()
            .filter(|value| !value.is_empty())
            .and_then(|value| match HeaderValue::try_from(value) {
                Ok(value) => Some(value),
                Err(error) => {
                    tracing::error!(%error, env = Self::ENV_DEPLOY_ID, "ignored: not a header value");
                    None
                }
            });
        let request_id_prefix = std::env::var(Self::ENV_REQUEST_ID_PREFIX).ok();
        let headers = Self {
            deploy_id,
            is_usage_enabled: Self::is_usage_enabled(),
            request_id_prefix,
            list_generation_paths,
        };
        headers.is_active().then_some(headers)
    }

    /// Whether `DYN_HTTP_USAGE_HEADERS` turns the usage headers on; read once.
    pub(crate) fn is_usage_enabled() -> bool {
        static IS_ENABLED: LazyLock<bool> =
            LazyLock::new(|| env_is_truthy(ProviderHeaders::ENV_USAGE_HEADERS));
        *IS_ENABLED
    }

    fn is_active(&self) -> bool {
        self.deploy_id.is_some() || self.is_usage_enabled || self.request_id_prefix.is_some()
    }

    /// Axum middleware that adds the headers to the answers of the routes it wraps.
    pub(crate) async fn middleware(
        State(provider): State<Arc<Self>>,
        mut request: Request,
        next: Next,
    ) -> Response {
        let generated_id = provider.assign_request_id(request.headers_mut());
        let is_generation = request.method() == Method::POST
            && provider
                .list_generation_paths
                .iter()
                .any(|path| path == request.uri().path());
        let mut response = next.run(request).await;
        if let Some(request_id) = generated_id
            && !response.headers().contains_key(Self::HEADER_REQUEST_ID)
        {
            response
                .headers_mut()
                .insert(Self::HEADER_REQUEST_ID, request_id);
        }
        if !is_generation || !response.status().is_success() {
            return response;
        }
        if let Some(deploy_id) = &provider.deploy_id {
            response
                .headers_mut()
                .insert(Self::HEADER_DEPLOY_ID, deploy_id.clone());
        }
        if provider.is_usage_enabled
            && Self::is_whole_json(response.headers())
            && !response
                .headers()
                .contains_key(Self::HEADER_USAGE_PROMPT_TOKENS)
        {
            return Self::with_whole_usage(response).await;
        }
        response
    }

    /// Name a request that has no `x-request-id`, when a prefix is configured.
    ///
    /// # Returns
    ///
    /// The id written into the request, or `None` when none was made.
    fn assign_request_id(&self, headers: &mut HeaderMap) -> Option<HeaderValue> {
        let prefix = self.request_id_prefix.as_deref()?;
        if headers.contains_key(Self::HEADER_REQUEST_ID) {
            return None;
        }
        let random: [u8; Self::REQUEST_ID_RANDOM_BYTES] = rand::random();
        let suffix: String = random.iter().map(|byte| format!("{byte:02x}")).collect();
        let value = HeaderValue::try_from(format!("{prefix}{suffix}")).ok()?;
        headers.insert(Self::HEADER_REQUEST_ID, value.clone());
        Some(value)
    }

    fn is_whole_json(headers: &HeaderMap) -> bool {
        headers
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|content_type| content_type.starts_with("application/json"))
    }

    /// The answer with the usage headers its body states.
    async fn with_whole_usage(response: Response) -> Response {
        let (mut parts, body) = response.into_parts();
        let bytes = match axum::body::to_bytes(body, Self::ANSWER_MAX_BYTES).await {
            Ok(bytes) => bytes,
            Err(error) => {
                tracing::warn!(%error, "answer body unreadable; usage headers not added");
                return (parts.status, parts.headers).into_response();
            }
        };
        if let Some(counts) = serde_json::from_slice::<Value>(&bytes)
            .ok()
            .as_ref()
            .and_then(UsageCounts::from_answer)
        {
            Self::insert_usage(&mut parts.headers, counts);
        }
        Response::from_parts(parts, Body::from(bytes))
    }

    fn insert_usage(headers: &mut HeaderMap, counts: UsageCounts) {
        for (name, count) in [
            (Self::HEADER_USAGE_PROMPT_TOKENS, counts.prompt_tokens),
            (Self::HEADER_USAGE_CACHED_TOKENS, counts.cached_tokens),
        ] {
            headers.insert(HeaderName::from_static(name), HeaderValue::from(count));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;
    use axum::routing::{get, post};
    use http_body_util::BodyExt;
    use serde_json::json;
    use tower::ServiceExt;

    fn router(provider: ProviderHeaders) -> axum::Router {
        axum::Router::new()
            .route(
                "/v1/chat/completions",
                post(|| async {
                    axum::Json(json!({
                        "object": "chat.completion",
                        "choices": [],
                        "usage": {"prompt_tokens": 24, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 16}}
                    }))
                }),
            )
            .route(
                "/v1/messages",
                post(|| async {
                    axum::Json(json!({
                        "type": "message",
                        "usage": {"input_tokens": 10, "output_tokens": 2, "cache_read_input_tokens": 80}
                    }))
                }),
            )
            .route(
                "/v1/responses",
                post(|| async {
                    axum::Json(json!({
                        "object": "response",
                        "usage": {"input_tokens": 7, "output_tokens": 1}
                    }))
                }),
            )
            .route(
                "/bad",
                post(|| async { (StatusCode::BAD_REQUEST, axum::Json(json!({"error": {}}))) }),
            )
            .route("/v1/models", get(|| async { axum::Json(json!({"data": []})) }))
            .layer(axum::middleware::from_fn_with_state(
                Arc::new(provider),
                ProviderHeaders::middleware,
            ))
    }

    fn provider() -> ProviderHeaders {
        ProviderHeaders {
            deploy_id: Some(HeaderValue::from_static("kimik31pro_nvl72_v0")),
            is_usage_enabled: true,
            request_id_prefix: Some("k3f-".to_string()),
            list_generation_paths: ["/v1/chat/completions", "/v1/messages", "/v1/responses"]
                .map(String::from)
                .to_vec(),
        }
    }

    async fn call(router: axum::Router, request: Request) -> (HeaderMap, Value) {
        let response = router.oneshot(request).await.unwrap();
        let headers = response.headers().clone();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        (headers, serde_json::from_slice(&bytes).unwrap())
    }

    fn post_to(path: &str) -> Request {
        Request::builder()
            .method("POST")
            .uri(path)
            .body(Body::empty())
            .unwrap()
    }

    #[tokio::test]
    async fn whole_answers_carry_deploy_id_and_usage() {
        for (path, prompt, cached) in [
            ("/v1/chat/completions", "24", "16"),
            ("/v1/messages", "90", "80"),
            ("/v1/responses", "7", "0"),
        ] {
            let (headers, body) = call(router(provider()), post_to(path)).await;
            assert_eq!(
                headers[ProviderHeaders::HEADER_DEPLOY_ID],
                "kimik31pro_nvl72_v0"
            );
            assert_eq!(
                headers[ProviderHeaders::HEADER_USAGE_PROMPT_TOKENS],
                prompt,
                "{path}"
            );
            assert_eq!(
                headers[ProviderHeaders::HEADER_USAGE_CACHED_TOKENS],
                cached,
                "{path}"
            );
            assert!(body.get("usage").is_some());
        }
    }

    #[tokio::test]
    async fn errors_and_reads_carry_no_provider_headers() {
        let (headers, _) = call(router(provider()), post_to("/bad")).await;
        assert!(headers.get(ProviderHeaders::HEADER_DEPLOY_ID).is_none());
        assert!(
            headers
                .get(ProviderHeaders::HEADER_USAGE_PROMPT_TOKENS)
                .is_none()
        );
        let request = Request::builder()
            .uri("/v1/models")
            .body(Body::empty())
            .unwrap();
        let (headers, _) = call(router(provider()), request).await;
        assert!(headers.get(ProviderHeaders::HEADER_DEPLOY_ID).is_none());
    }

    #[tokio::test]
    async fn request_id_is_kept_or_generated() {
        let request = Request::builder()
            .method("POST")
            .uri("/bad")
            .header(ProviderHeaders::HEADER_REQUEST_ID, "gw-123")
            .body(Body::empty())
            .unwrap();
        let echo = axum::Router::new()
            .route(
                "/bad",
                post(|headers: HeaderMap| async move {
                    headers[ProviderHeaders::HEADER_REQUEST_ID]
                        .to_str()
                        .unwrap()
                        .to_string()
                }),
            )
            .layer(axum::middleware::from_fn_with_state(
                Arc::new(provider()),
                ProviderHeaders::middleware,
            ));
        let response = echo.clone().oneshot(request).await.unwrap();
        assert!(
            response
                .headers()
                .get(ProviderHeaders::HEADER_REQUEST_ID)
                .is_none()
        );
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(&bytes[..], b"gw-123");

        let response = echo.oneshot(post_to("/bad")).await.unwrap();
        let generated = response.headers()[ProviderHeaders::HEADER_REQUEST_ID]
            .to_str()
            .unwrap()
            .to_string();
        assert!(generated.starts_with("k3f-"));
        assert_eq!(generated.len(), "k3f-".len() + 24);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(&bytes[..], generated.as_bytes());
    }

    #[tokio::test]
    async fn usage_off_leaves_body_unread() {
        let provider = ProviderHeaders {
            is_usage_enabled: false,
            ..provider()
        };
        let (headers, _) = call(router(provider), post_to("/v1/chat/completions")).await;
        assert!(
            headers
                .get(ProviderHeaders::HEADER_USAGE_PROMPT_TOKENS)
                .is_none()
        );
        assert_eq!(
            headers[ProviderHeaders::HEADER_DEPLOY_ID],
            "kimik31pro_nvl72_v0"
        );
    }

    #[tokio::test]
    async fn usage_set_by_the_chat_processor_is_kept() {
        let app = axum::Router::new()
            .route(
                "/v1/chat/completions",
                post(|| async {
                    (
                        [
                            (ProviderHeaders::HEADER_USAGE_PROMPT_TOKENS, "21"),
                            (ProviderHeaders::HEADER_USAGE_CACHED_TOKENS, "0"),
                        ],
                        axum::Json(
                            json!({"object": "chat.completion", "usage": {"prompt_tokens": 24}}),
                        ),
                    )
                }),
            )
            .route(
                "/v1/completions",
                post(|| async { axum::Json(json!({"object": "text_completion"})) }),
            )
            .layer(axum::middleware::from_fn_with_state(
                Arc::new(provider()),
                ProviderHeaders::middleware,
            ));
        let (headers, _) = call(app.clone(), post_to("/v1/chat/completions")).await;
        assert_eq!(headers[ProviderHeaders::HEADER_USAGE_PROMPT_TOKENS], "21");
        let (headers, _) = call(app, post_to("/v1/completions")).await;
        assert!(headers.get(ProviderHeaders::HEADER_DEPLOY_ID).is_none());
    }

    #[test]
    fn unknown_answers_state_no_usage() {
        assert_eq!(
            UsageCounts::from_answer(&json!({"object": "list", "usage": {"prompt_tokens": 3}})),
            None
        );
        assert_eq!(
            UsageCounts::from_answer(&json!({"object": "chat.completion"})),
            None
        );
    }
}
