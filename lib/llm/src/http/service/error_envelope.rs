// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use dynamo_runtime::config::env_is_truthy;
use serde_json::{Map, Value, json};

use super::error::Protocol;
use super::service_v2::path_within_namespace;

/// The public API surface a request path belongs to, which fixes its error shape.
#[derive(Debug, Clone, Default)]
pub(crate) struct ApiSurface {
    /// Base path of the Anthropic Messages API, `None` when it is not served.
    anthropic_path: Option<Arc<str>>,
}

impl ApiSurface {
    /// The surface of a frontend that serves the Anthropic Messages API under
    /// `anthropic_path`, or none of it.
    pub(crate) fn new(anthropic_path: Option<Arc<str>>) -> Self {
        Self { anthropic_path }
    }

    /// Base path of the Anthropic Messages API, `None` when it is not served.
    pub(crate) fn anthropic_path(&self) -> Option<&str> {
        self.anthropic_path.as_deref()
    }

    /// The protocol whose error shape answers a request for `path`.
    pub(crate) fn protocol_of(&self, path: &str) -> Protocol {
        match self.anthropic_path.as_deref() {
            Some(namespace) if path_within_namespace(path, namespace) => Protocol::Anthropic,
            _ => Protocol::OpenAi,
        }
    }
}

/// Rewrites every error answer into the error shape of the protocol the client
/// speaks: `{"error": {"object", "message", "type", "param", "code"}}` for OpenAI
/// routes and `{"type": "error", "error": {"type", "message"}}` for Anthropic
/// Messages.
///
/// Dynamo's own handlers answer most errors with a top-level
/// `{"message", "type", "code"}` object, which OpenAI clients and the vendor
/// stream specification (P0.17) do not accept. The OpenAI `type` is the one the
/// replaced SGLang front sent: `BadRequestError` for 400, `NotFoundError` for
/// 404, otherwise the type the error already states or the status's reason
/// phrase; `code` is the status. A 400 that rejects a prompt for the context
/// window is `invalid_request_error` with code `context_length_exceeded` and
/// param `messages`, as OpenAI sends it.
#[derive(Debug, Clone)]
pub(crate) struct ErrorEnvelope {
    surface: ApiSurface,
}

impl ErrorEnvelope {
    /// Environment switch; any truthy value turns the rewrite on.
    pub(crate) const ENV_ENABLE: &str = "DYN_HTTP_ERROR_ENVELOPE";
    /// Error bodies larger than this pass unchanged.
    const BODY_MAX_BYTES: usize = 1 << 20;
    /// OpenAI `error.object` of every error.
    const OPENAI_OBJECT_ERROR: &str = "error";
    /// OpenAI `error.type` of a context-window rejection.
    const OPENAI_TYPE_INVALID_REQUEST: &str = "invalid_request_error";
    /// OpenAI `error.type` of other 400 answers.
    const OPENAI_TYPE_BAD_REQUEST: &str = "BadRequestError";
    /// OpenAI `error.type` of 404 answers.
    const OPENAI_TYPE_NOT_FOUND: &str = "NotFoundError";
    /// OpenAI `error.type` of a status without a reason phrase.
    const OPENAI_TYPE_FALLBACK: &str = "Error";
    /// OpenAI `error.code` of a prompt too long for the context window.
    pub(crate) const CODE_CONTEXT_LENGTH_EXCEEDED: &str = "context_length_exceeded";
    /// OpenAI `error.param` blamed for a context-window rejection.
    pub(crate) const PARAM_MESSAGES: &str = "messages";
    /// `details.type` Dynamo writes on a structured context-length rejection.
    const DETAILS_TYPE_CONTEXT_LENGTH: &str = "context_length";
    /// Lower-case phrases that mark a 400 as a context-window rejection, from
    /// Dynamo's preprocessor, the SGLang chat processor and the SGLang engine.
    const LIST_CONTEXT_PHRASES: [&str; 4] = [
        "maximum input length",
        "context length",
        "context window",
        "combined input and output tokens",
    ];
    /// Anthropic's top-level `type` of an error body.
    const ANTHROPIC_TYPE_ERROR: &str = "error";
    /// Anthropic `error.type` when no status-specific type applies.
    const ANTHROPIC_TYPE_API_ERROR: &str = "api_error";

    /// The rewrite configured by [`Self::ENV_ENABLE`], or `None` when it is off.
    pub(crate) fn from_env(surface: ApiSurface) -> Option<Self> {
        env_is_truthy(Self::ENV_ENABLE).then(|| Self::new(surface))
    }

    /// A rewrite for the routes of `surface`.
    pub(crate) fn new(surface: ApiSurface) -> Self {
        Self { surface }
    }

    /// Axum middleware that rewrites the error answers of the routes it wraps.
    pub(crate) async fn middleware(
        State(envelope): State<Arc<Self>>,
        request: Request,
        next: Next,
    ) -> Response {
        let protocol = envelope.surface.protocol_of(request.uri().path());
        let response = next.run(request).await;
        if !Self::is_rewritable(&response) {
            return response;
        }
        let (mut parts, body) = response.into_parts();
        let bytes = match axum::body::to_bytes(body, Self::BODY_MAX_BYTES).await {
            Ok(bytes) => bytes,
            Err(error) => {
                tracing::warn!(%error, "error body not rewritten: unreadable or too large");
                return (parts.status, parts.headers).into_response();
            }
        };
        let reshaped = Self::reshape(protocol, parts.status, &bytes);
        parts.headers.remove(header::CONTENT_LENGTH);
        parts.headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        Response::from_parts(parts, Body::from(reshaped.to_string()))
    }

    /// An error answer in `protocol`'s shape, for errors the frontend raises itself.
    ///
    /// # Arguments
    ///
    /// * `code` - the OpenAI `error.code`; `None` writes the HTTP status
    pub(crate) fn response(
        protocol: Protocol,
        status: StatusCode,
        message: &str,
        code: Option<&str>,
    ) -> Response {
        let body = match protocol {
            Protocol::OpenAi => {
                let code = code.map_or_else(|| json!(status.as_u16()), |code| json!(code));
                Self::openai_body(&OpenAiError {
                    message,
                    error_type: Self::openai_type_for(status, None),
                    param: None,
                    code,
                })
            }
            Protocol::Anthropic => Self::anthropic_body(status, message),
        };
        (status, axum::Json(body)).into_response()
    }

    /// Whether a response is an error whose body may be rewritten.
    fn is_rewritable(response: &Response) -> bool {
        let status = response.status();
        if !(status.is_client_error() || status.is_server_error()) {
            return false;
        }
        let content_type = response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default();
        !content_type.starts_with("text/event-stream")
    }

    /// The body of an error answer in `protocol`'s shape.
    fn reshape(protocol: Protocol, status: StatusCode, bytes: &[u8]) -> Value {
        let parsed = serde_json::from_slice::<Value>(bytes).ok();
        match protocol {
            Protocol::OpenAi => Self::reshape_openai(status, parsed.as_ref(), bytes),
            Protocol::Anthropic => Self::reshape_anthropic(status, parsed.as_ref(), bytes),
        }
    }

    fn reshape_openai(status: StatusCode, parsed: Option<&Value>, bytes: &[u8]) -> Value {
        let inner = parsed.and_then(Self::inner_error);
        let message = Self::message_of(status, inner, bytes);
        let is_context_length =
            status == StatusCode::BAD_REQUEST && Self::is_context_length(&message, inner);
        let field = |name: &str| inner.and_then(|error| error.get(name));
        let is_enveloped =
            parsed.is_some_and(|body| body.get("error").is_some_and(Value::is_object));
        let stated_type = field("type")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty());
        let error_type = if is_context_length {
            Self::OPENAI_TYPE_INVALID_REQUEST
        } else if is_enveloped && let Some(stated_type) = stated_type {
            stated_type
        } else {
            Self::openai_type_for(status, stated_type)
        };
        let param = field("param")
            .and_then(Value::as_str)
            .or(is_context_length.then_some(Self::PARAM_MESSAGES));
        let code = if is_context_length {
            json!(Self::CODE_CONTEXT_LENGTH_EXCEEDED)
        } else {
            field("code")
                .filter(|code| code.is_string() || code.is_number())
                .cloned()
                .unwrap_or_else(|| json!(status.as_u16()))
        };
        Self::openai_body(&OpenAiError {
            message: &message,
            error_type,
            param,
            code,
        })
    }

    fn reshape_anthropic(status: StatusCode, parsed: Option<&Value>, bytes: &[u8]) -> Value {
        if let Some(body) = parsed
            && body.get("type").and_then(Value::as_str) == Some(Self::ANTHROPIC_TYPE_ERROR)
            && body.get("error").is_some_and(Value::is_object)
        {
            return body.clone();
        }
        let inner = parsed.and_then(Self::inner_error);
        Self::anthropic_body(status, &Self::message_of(status, inner, bytes))
    }

    /// The object holding an error's fields: the `error` member of an
    /// enveloped body, or the body itself when it states a message.
    fn inner_error(body: &Value) -> Option<&Map<String, Value>> {
        let object = body.as_object()?;
        match object.get("error") {
            Some(Value::Object(error)) => Some(error),
            _ if object.get("message").is_some_and(Value::is_string) => Some(object),
            _ => None,
        }
    }

    /// The human-readable message of an error, never empty.
    fn message_of(status: StatusCode, inner: Option<&Map<String, Value>>, bytes: &[u8]) -> String {
        let stated = inner
            .and_then(|error| error.get("message"))
            .and_then(Value::as_str)
            .map(str::to_owned)
            .or_else(|| {
                inner
                    .is_none()
                    .then(|| String::from_utf8_lossy(bytes).trim().to_owned())
            })
            .filter(|message| !message.is_empty());
        stated.unwrap_or_else(|| {
            status
                .canonical_reason()
                .unwrap_or("Request failed")
                .to_owned()
        })
    }

    /// Whether a 400 rejects the prompt for the model's context window.
    fn is_context_length(message: &str, inner: Option<&Map<String, Value>>) -> bool {
        let is_structured = inner
            .and_then(|error| error.get("details"))
            .and_then(|details| details.get("type"))
            .and_then(Value::as_str)
            == Some(Self::DETAILS_TYPE_CONTEXT_LENGTH);
        let message = message.to_lowercase();
        is_structured
            || Self::LIST_CONTEXT_PHRASES
                .iter()
                .any(|phrase| message.contains(phrase))
    }

    /// The OpenAI `error.type` of a status, given the type Dynamo stated, if any.
    fn openai_type_for(status: StatusCode, stated_type: Option<&str>) -> &str {
        match status {
            StatusCode::BAD_REQUEST => Self::OPENAI_TYPE_BAD_REQUEST,
            StatusCode::NOT_FOUND => Self::OPENAI_TYPE_NOT_FOUND,
            _ => stated_type
                .or_else(|| status.canonical_reason())
                .unwrap_or(Self::OPENAI_TYPE_FALLBACK),
        }
    }

    fn openai_body(error: &OpenAiError<'_>) -> Value {
        json!({
            "error": {
                "object": Self::OPENAI_OBJECT_ERROR,
                "message": error.message,
                "type": error.error_type,
                "param": error.param,
                "code": error.code,
            }
        })
    }

    fn anthropic_body(status: StatusCode, message: &str) -> Value {
        json!({
            "type": Self::ANTHROPIC_TYPE_ERROR,
            "error": {
                "type": super::anthropic::anthropic_error_type_for_status(
                    status,
                    Self::ANTHROPIC_TYPE_API_ERROR,
                ),
                "message": message,
            }
        })
    }
}

/// Request values quoted in error texts as the replaced Python front quoted
/// them, so clients matching those texts keep working.
pub(crate) struct FrontQuote;

impl FrontQuote {
    /// A JSON value as Python's `repr` writes it: strings in single quotes,
    /// `None`, `True` and `False`.
    pub(crate) fn repr(value: &Value) -> String {
        match value {
            Value::Null => "None".to_string(),
            Value::Bool(true) => "True".to_string(),
            Value::Bool(false) => "False".to_string(),
            Value::String(text) => format!("'{text}'"),
            other => other.to_string(),
        }
    }

    /// The Python type name of a parsed JSON value.
    pub(crate) fn type_name(value: &Value) -> &'static str {
        match value {
            Value::Null => "NoneType",
            Value::Bool(_) => "bool",
            Value::Number(number) if number.is_f64() => "float",
            Value::Number(_) => "int",
            Value::String(_) => "str",
            Value::Array(_) => "list",
            Value::Object(_) => "dict",
        }
    }
}

/// The fields of an OpenAI error object.
struct OpenAiError<'a> {
    message: &'a str,
    error_type: &'a str,
    param: Option<&'a str>,
    code: Value,
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::{get, post};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    fn surface() -> ApiSurface {
        ApiSurface::new(Some(Arc::from("/v1/messages")))
    }

    async fn call(router: axum::Router, method: &str, path: &str) -> (StatusCode, Value) {
        let request = Request::builder()
            .method(method)
            .uri(path)
            .body(Body::empty())
            .unwrap();
        let response = router.oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    fn wrapped(router: axum::Router) -> axum::Router {
        router.layer(axum::middleware::from_fn_with_state(
            Arc::new(ErrorEnvelope::new(surface())),
            ErrorEnvelope::middleware,
        ))
    }

    #[tokio::test]
    async fn dynamo_validation_error_becomes_openai_envelope() {
        let router = wrapped(axum::Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                (
                    StatusCode::BAD_REQUEST,
                    axum::Json(json!({
                        "message": "Validation: Temperature must be between 0 and 2, got 7",
                        "type": "Bad Request",
                        "code": 400
                    })),
                )
            }),
        ));
        let (status, body) = call(router, "POST", "/v1/chat/completions").await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            body,
            json!({"error": {
                "object": "error",
                "message": "Validation: Temperature must be between 0 and 2, got 7",
                "type": "BadRequestError",
                "param": null,
                "code": 400
            }})
        );
    }

    #[tokio::test]
    async fn context_window_rejection_gets_context_length_code() {
        let list_messages = [
            "This model's maximum input length is 1048570 tokens. However, your messages \
             resulted in 1048600 tokens. Please reduce the length of the messages.",
            "The prompt has 1048580 input tokens, leaving no room for generation within the \
             1048576-token context window. Please reduce the input length.",
            "This model's maximum context length is 1048576 tokens. However, your messages \
             resulted in 1048600 tokens. Please reduce the length of the messages.",
            "This model accepts at most 1048576 combined input and output tokens. The request \
             has 1000000 input tokens and asks for 131072 output tokens.",
        ];
        for message in list_messages {
            let router = wrapped(axum::Router::new().route(
                "/v1/chat/completions",
                post(move || async move {
                    (
                        StatusCode::BAD_REQUEST,
                        axum::Json(json!({"message": message, "type": "Bad Request", "code": 400})),
                    )
                }),
            ));
            let (_, body) = call(router, "POST", "/v1/chat/completions").await;
            assert_eq!(
                body["error"]["code"], "context_length_exceeded",
                "{message}"
            );
            assert_eq!(body["error"]["param"], "messages");
            assert_eq!(body["error"]["type"], "invalid_request_error");
            assert_eq!(body["error"]["message"], message);
        }
    }

    #[tokio::test]
    async fn structured_context_details_get_context_length_code() {
        let router = wrapped(axum::Router::new().route(
            "/v1/completions",
            post(|| async {
                (
                    StatusCode::BAD_REQUEST,
                    axum::Json(json!({
                        "message": "Invalid request",
                        "type": "Bad Request",
                        "code": 400,
                        "details": {"type": "context_length", "limit": 8, "actual": 9}
                    })),
                )
            }),
        ));
        let (_, body) = call(router, "POST", "/v1/completions").await;
        assert_eq!(body["error"]["code"], "context_length_exceeded");
        assert!(body["error"].get("details").is_none());
    }

    #[tokio::test]
    async fn not_found_is_not_found_error() {
        let router = wrapped(axum::Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                (
                    StatusCode::NOT_FOUND,
                    axum::Json(
                        json!({"message": "Model not found", "type": "Not Found", "code": 404}),
                    ),
                )
            }),
        ));
        let (_, body) = call(router, "POST", "/v1/chat/completions").await;
        assert_eq!(body["error"]["type"], "NotFoundError");
        assert_eq!(body["error"]["code"], 404);
    }

    #[tokio::test]
    async fn enveloped_error_keeps_its_fields() {
        let router = wrapped(axum::Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                (
                    StatusCode::BAD_REQUEST,
                    axum::Json(json!({"error": {
                        "message": "n must be 1",
                        "type": "invalid_request_error",
                        "param": "n",
                        "code": "unsupported_value"
                    }})),
                )
            }),
        ));
        let (_, body) = call(router, "POST", "/v1/chat/completions").await;
        assert_eq!(body["error"]["param"], "n");
        assert_eq!(body["error"]["code"], "unsupported_value");
    }

    #[tokio::test]
    async fn empty_and_text_bodies_get_a_message() {
        let router = wrapped(
            axum::Router::new()
                .route(
                    "/v1/models",
                    get(|| async { StatusCode::METHOD_NOT_ALLOWED }),
                )
                .route(
                    "/v1/completions",
                    post(|| async { (StatusCode::UNPROCESSABLE_ENTITY, "missing field `model`") }),
                ),
        );
        let (status, body) = call(router.clone(), "GET", "/v1/models").await;
        assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(body["error"]["message"], "Method Not Allowed");
        assert_eq!(body["error"]["type"], "Method Not Allowed");
        let (_, body) = call(router, "POST", "/v1/completions").await;
        assert_eq!(body["error"]["message"], "missing field `model`");
    }

    #[tokio::test]
    async fn other_statuses_keep_the_stated_type() {
        let router = wrapped(
            axum::Router::new()
                .route(
                    "/v1/chat/completions",
                    post(|| async {
                        (
                            StatusCode::from_u16(529).unwrap(),
                            axum::Json(json!({"message": "Service temporarily overloaded", "type": "Overloaded", "code": 529})),
                        )
                    }),
                )
                .route(
                    "/v1/responses",
                    post(|| async {
                        (
                            StatusCode::TOO_MANY_REQUESTS,
                            axum::Json(json!({"message": "busy", "type": "Too Many Requests", "code": 429})),
                        )
                    }),
                ),
        );
        let (_, body) = call(router.clone(), "POST", "/v1/chat/completions").await;
        assert_eq!(body["error"]["type"], "Overloaded");
        assert_eq!(body["error"]["code"], 529);
        let (_, body) = call(router, "POST", "/v1/responses").await;
        assert_eq!(body["error"]["type"], "Too Many Requests");
    }

    #[tokio::test]
    async fn messages_routes_get_anthropic_envelope() {
        let router = wrapped(
            axum::Router::new()
                .route(
                    "/v1/messages",
                    post(|| async {
                        (
                            StatusCode::TOO_MANY_REQUESTS,
                            axum::Json(json!({"message": "busy", "type": "Too Many Requests", "code": 429})),
                        )
                    }),
                )
                .route(
                    "/v1/messages/count_tokens",
                    post(|| async {
                        (
                            StatusCode::BAD_REQUEST,
                            axum::Json(json!({"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}, "request_id": "r"})),
                        )
                    }),
                ),
        );
        let (_, body) = call(router.clone(), "POST", "/v1/messages").await;
        assert_eq!(
            body,
            json!({"type": "error", "error": {"type": "rate_limit_error", "message": "busy"}})
        );
        let (_, body) = call(router, "POST", "/v1/messages/count_tokens").await;
        assert_eq!(body["request_id"], "r");
        assert_eq!(body["error"]["message"], "bad");
    }

    #[tokio::test]
    async fn success_and_streams_pass_unchanged() {
        let router = wrapped(
            axum::Router::new()
                .route(
                    "/ok",
                    get(|| async { axum::Json(json!({"message": "fine"})) }),
                )
                .route(
                    "/sse",
                    get(|| async {
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            [(header::CONTENT_TYPE, "text/event-stream")],
                            "data: {\"message\":\"x\"}\n\n",
                        )
                    }),
                ),
        );
        let (status, body) = call(router.clone(), "GET", "/ok").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, json!({"message": "fine"}));
        let request = Request::builder().uri("/sse").body(Body::empty()).unwrap();
        let response = router.oneshot(request).await.unwrap();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(&bytes[..], b"data: {\"message\":\"x\"}\n\n");
    }

    #[test]
    fn surface_matches_whole_path_segments() {
        let surface = surface();
        assert_eq!(surface.protocol_of("/v1/messages"), Protocol::Anthropic);
        assert_eq!(
            surface.protocol_of("/v1/messages/count_tokens"),
            Protocol::Anthropic
        );
        assert_eq!(surface.protocol_of("/v1/messagesx"), Protocol::OpenAi);
        assert_eq!(
            ApiSurface::default().protocol_of("/v1/messages"),
            Protocol::OpenAi
        );
    }
}
